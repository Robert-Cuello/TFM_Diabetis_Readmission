library(multgee)

args <- commandArgs(trailingOnly = TRUE)

modeling_dir <- args[1]
output_dir <- args[2]

if (any(file.exists(file.path(output_dir, c("model_independence.rds", "model_time.exch.rds"))))) {
    stop("A fitted baseline model already exists in ", output_dir, ".")
}

inputs <- read.csv(
    file.path(modeling_dir, "statistical_inputs.csv"),
    check.names = FALSE
)

train <- inputs[inputs$split == "train", ]
validation <- inputs[inputs$split == "validation", ]

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

id_cols <- c("encounter_id", "patient_nbr")
metadata_cols <- c(id_cols, "readmitted", "split")

features <- setdiff(names(train), metadata_cols)

# Order encounters within each patient.
train <- train[order(train$patient_nbr, train$encounter_id), ]

patient <- train$patient_nbr
occasion <- sequence(rle(patient)$lengths)

x_train <- train[, features, drop = FALSE]
x_validation <- validation[, features, drop = FALSE]

# Convert predictor names to valid R formula names.
r_names <- make.names(features, unique = TRUE)

names(x_train) <- r_names
names(x_validation) <- r_names

# Outcome class 2 is the reference category.
x_train$readmitted <- factor(train$readmitted, levels = c(0, 1, 2))

model_formula <- reformulate(r_names, response = "readmitted")

train_design <- model.matrix(model_formula, x_train)

validation_design <- model.matrix(
    delete.response(terms(model_formula)),
    x_validation
)

stopifnot(identical(colnames(train_design), colnames(validation_design)))

feature_names <- c("(Intercept)", features)
p <- length(feature_names)

control <- LORgee_control(
    tolerance = 1e-6,
    maxiter = 60,
    TRACE = TRUE
)

# Initial coefficients based on training prevalence.
counts <- table(x_train$readmitted)

start <- numeric(2 * p)
start[1] <- log(counts[1] / counts[3])
start[p + 1] <- log(counts[2] / counts[3])

# Working independence.
set.seed(42)

fit_independence <- nomLORgee(
    formula = model_formula,
    data = x_train,
    id = patient,
    repeated = occasion,
    LORstr = "independence",
    bstart = start,
    control = control
)

stopifnot(isTRUE(fit_independence$convergence$conv))

# Time exchangeability.
set.seed(42)

fit_time_exch <- nomLORgee(
    formula = model_formula,
    data = x_train,
    id = patient,
    repeated = occasion,
    LORstr = "time.exch",
    bstart = coef(fit_independence),
    control = control
)

stopifnot(isTRUE(fit_time_exch$convergence$conv))

extract_coefficients <- function(fit) {

    estimates <- coef(fit)
    robust_se <- sqrt(diag(vcov(fit)))

    data.frame(
        contrast = rep(c("0 vs 2", "1 vs 2"), each = p),
        feature = rep(feature_names, 2),
        estimate = unname(estimates),
        robust_se = unname(robust_se),
        ci_low = unname(estimates - qnorm(0.975) * robust_se),
        ci_high = unname(estimates + qnorm(0.975) * robust_se)
    )
}


predict_probabilities <- function(fit, design) {

    beta_matrix <- matrix(coef(fit), ncol = 2)

    logits <- cbind(design %*% beta_matrix, 0)

    # Numerically stable softmax.
    shifted <- sweep(logits, 1, apply(logits, 1, max), "-")

    exp_logits <- exp(shifted)
    probabilities <- exp_logits / rowSums(exp_logits)

    colnames(probabilities) <- c("prob_0", "prob_1", "prob_2")

    return(probabilities)
}

fits <- list(
    independence = fit_independence,
    "time.exch" = fit_time_exch
)

expected_coefficients <- c(
    "beta10", paste0(r_names, ":1"),
    "beta20", paste0(r_names, ":2")
)

fit_rows <- list()

for (model in names(fits)) {

    fit <- fits[[model]]

    stopifnot(
        identical(names(coef(fit)), expected_coefficients),
        all(is.finite(coef(fit)))
    )

    # Verify the probability reconstruction.
    stopifnot(
        max(abs(fitted(fit) - predict_probabilities(fit, train_design))) < 1e-8
    )

    probabilities <- predict_probabilities(fit, validation_design)

    predictions <- cbind(validation[, id_cols], probabilities)

    saveRDS(
        fit,
        file.path(output_dir, paste0("model_", model, ".rds"))
    )

    write.csv(
        extract_coefficients(fit),
        file.path(output_dir, paste0("coefficients_", model, ".csv")),
        row.names = FALSE
    )

    write.csv(
        predictions,
        file.path(output_dir, paste0("validation_predictions_", model, ".csv")),
        row.names = FALSE
    )

    fit_rows[[model]] <- data.frame(
        model = model,
        converged = fit$convergence$conv,
        iterations = fit$convergence$niter,
        criterion = fit$convergence$criterion
    )
}

writeLines(
    capture.output(sessionInfo()),
    file.path(output_dir, "r_session_info.txt")
)

fit_summary <- do.call(rbind, fit_rows)

write.csv(
    fit_summary,
    file.path(output_dir, "fit_summary.csv"),
    row.names = FALSE
)

print(fit_summary)
