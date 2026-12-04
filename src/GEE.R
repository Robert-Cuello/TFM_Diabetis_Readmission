# Fit the nominal multinomial GEE reference models for hospital readmission.
# Python launches Rscript --vanilla with two directory arguments after GEE.R.
# The first contains statistical_inputs.csv and the second receives the fitted
# models, coefficient tables, validation probabilities and run details.
library(multgee)

args <- commandArgs(trailingOnly = TRUE)

modeling_dir <- args[1]
output_dir <- args[2]

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# Keep the original predictor labels in the CSV for reporting.
df <- read.csv(
    file.path(modeling_dir, "statistical_inputs.csv"),
    check.names = FALSE
)

# Estimate coefficients on train and reserve validation for prediction.
train <- df[df$split == "train", ]
validation <- df[df$split == "validation", ]

metadata_cols <- c(
    "encounter_id",
    "patient_nbr",
    "readmitted",
    "split"
)

# Identifiers, outcome and split identify rows and clusters outside the design.
features <- setdiff(names(df), metadata_cols)

# Put each patient's rows together and order them by encounter ID.
train <- train[
    order(train$patient_nbr, train$encounter_id),
]

patient <- train$patient_nbr

# Each contiguous run is one patient, so the position counter restarts at 1.
occasion <- sequence(rle(patient)$lengths)

x_train <- train[, features, drop = FALSE]
x_validation <- validation[, features, drop = FALSE]

# Use the same formula-safe names in both designs. Report the original CSV
# labels alongside the estimates after fitting.
r_names <- make.names(features, unique = TRUE)

names(x_train) <- r_names
names(x_validation) <- r_names

# The last factor level (>30 days, class 2) is the multinomial reference.
# nomLORgee estimates contrasts for classes 0 and 1 against that reference.
x_train$readmitted <- factor(
    train$readmitted,
    levels = c(0, 1, 2)
)

model_formula <- reformulate(
    r_names,
    response = "readmitted"
)

# The formula supplies the intercept for both designs. Remove the response
# from the validation formula so construction uses predictor values alone.
train_design <- model.matrix(
    model_formula,
    x_train
)

validation_design <- model.matrix(
    delete.response(terms(model_formula)),
    x_validation
)

feature_names <- c("(Intercept)", features)

p <- length(feature_names)

# The coefficient vectors must multiply matching columns in both designs.
stopifnot(
    identical(
        colnames(train_design),
        colnames(validation_design)
    )
)

seed <- 42

control <- LORgee_control(
    tolerance = 1e-6,
    maxiter = 60,
    TRACE = TRUE
)

counts <- table(x_train$readmitted)

# Initialize the intercepts with log prevalence ratios against class 2.
# Each contrast has p coefficients, with its predictor slopes starting at 0.
start <- numeric(2 * p)

start[1] <- log(counts[1] / counts[3])
start[p + 1] <- log(counts[2] / counts[3])

# The first fit uses working independence within patient clusters. The cluster
# IDs still determine the sandwich covariance used for inference.
set.seed(seed)

gee_independence <- nomLORgee(
    formula = model_formula,
    data = x_train,
    id = patient,
    repeated = occasion,
    LORstr = "independence",
    bstart = start,
    control = control
)

print("Independence GEE")
print(gee_independence$convergence)

# Use the first fit as a starting point only after it has converged.
stopifnot(
    isTRUE(gee_independence$convergence$conv)
)


# Time exchangeability uses the same local odds-ratio structure for all pairs
# of occasions within a patient. Start from the independence coefficients to
# give the second fit an initial estimate under the same marginal mean model.
set.seed(seed)

gee_time_exch <- nomLORgee(
    formula = model_formula,
    data = x_train,
    id = patient,
    repeated = occasion,
    LORstr = "time.exch",
    bstart = coef(gee_independence),
    control = control
)

print("Time-exchangeable GEE")
print(gee_time_exch$convergence)

# Export and predict only after the second fit has converged as well.
stopifnot(
    isTRUE(gee_time_exch$convergence$conv)
)


# Given a converged nomLORgee fit, return a table of estimates, patient-cluster
# robust standard errors and 95% Wald intervals on the log-odds scale.
# The two coefficient blocks use the shared design labels in feature_names.
extract_coefficients <- function(fit) {

    estimates <- coef(fit)
    # vcov() defaults to the sandwich covariance. Its diagonal gives variances.
    robust_se <- sqrt(diag(vcov(fit)))

    coefficients <- data.frame(
        contrast = rep(c("0 vs 2", "1 vs 2"), each = p),
        feature = rep(feature_names, 2),
        estimate = unname(estimates),
        robust_se = unname(robust_se)
    )

    coefficients$ci_low <- coefficients$estimate -
        qnorm(0.975) * coefficients$robust_se

    coefficients$ci_high <- coefficients$estimate +
        qnorm(0.975) * coefficients$robust_se

    return(coefficients)
}

coefficients_independence <- extract_coefficients(
    gee_independence
)

coefficients_time_exch <- extract_coefficients(
    gee_time_exch
)

head(coefficients_independence)
head(coefficients_time_exch)

# Check the stored contrast and feature order before reshaping coefficients.
expected_coefficients <- c(
    "beta10",
    paste0(r_names, ":1"),
    "beta20",
    paste0(r_names, ":2")
)

stopifnot(
    identical(
        names(coef(gee_independence)),
        expected_coefficients
    ),
    identical(
        names(coef(gee_time_exch)),
        expected_coefficients
    )
)

# Given a fitted model and a design matrix with the fitted column order,
# return a matrix of class 0, 1 and 2 probabilities in design-row order.
# Multiplication gives the two fitted log odds against the reference class.
predict_probabilities <- function(fit, design) {

    beta <- coef(fit)

    beta_matrix <- matrix(beta, ncol = 2)

    logits <- design %*% beta_matrix

    # Class 2 has zero log odds relative to itself.
    logits <- cbind(logits, 0)

    # Subtract each row maximum to keep exponentiation stable. The common
    # shift cancels when the exponentiated scores are normalized.
    shifted <- sweep(
        logits,
        1,
        apply(logits, 1, max),
        "-"
    )

    exp_logits <- exp(shifted)

    probabilities <- exp_logits / rowSums(exp_logits)

    colnames(probabilities) <- c(
        "prob_0",
        "prob_1",
        "prob_2"
    )

    return(probabilities)
}

# Reproduce the fitted train probabilities to check the coefficient layout
# and class order before applying the same calculation to validation.
stopifnot(
    max(abs(
        fitted(gee_independence) -
        predict_probabilities(gee_independence, train_design)
    )) < 1e-8,

    max(abs(
        fitted(gee_time_exch) -
        predict_probabilities(gee_time_exch, train_design)
    )) < 1e-8
)

probabilities_independence <- predict_probabilities(
    gee_independence,
    validation_design
)

probabilities_time_exch <- predict_probabilities(
    gee_time_exch,
    validation_design
)

# Attach row keys so Python can align predictions with the observed outcomes.
validation_ids <- validation[, c(
    "encounter_id",
    "patient_nbr"
)]

predictions_independence <- cbind(
    validation_ids,
    probabilities_independence
)

predictions_time_exch <- cbind(
    validation_ids,
    probabilities_time_exch
)

# Require a finite, normalized probability vector for every validation row.
stopifnot(
    all(is.finite(probabilities_independence)),
    all(is.finite(probabilities_time_exch)),
    all(abs(rowSums(probabilities_independence) - 1) < 1e-12),
    all(abs(rowSums(probabilities_time_exch) - 1) < 1e-12)
)

fit_summary <- data.frame(
    model = c("independence", "time.exch"),

    converged = c(
        gee_independence$convergence$conv,
        gee_time_exch$convergence$conv
    ),

    iterations = c(
        gee_independence$convergence$niter,
        gee_time_exch$convergence$niter
    ),

    criterion = c(
        gee_independence$convergence$criterion,
        gee_time_exch$convergence$criterion
    )
)

print(fit_summary)


# The RDS files retain the fitted objects for later inspection in R.
saveRDS(
    gee_independence,
    file.path(output_dir, "model_independence.rds")
)

saveRDS(
    gee_time_exch,
    file.path(output_dir, "model_time.exch.rds")
)

# Python reads these tables to interpret the contrasts and obtain odds ratios.
write.csv(
    coefficients_independence,
    file.path(output_dir, "coefficients_independence.csv"),
    row.names = FALSE
)

write.csv(
    coefficients_time_exch,
    file.path(output_dir, "coefficients_time.exch.csv"),
    row.names = FALSE
)

# The evaluation notebook uses these keyed probabilities for its metrics.
write.csv(
    predictions_independence,
    file.path(output_dir, "validation_predictions_independence.csv"),
    row.names = FALSE
)

write.csv(
    predictions_time_exch,
    file.path(output_dir, "validation_predictions_time.exch.csv"),
    row.names = FALSE
)

# Record convergence diagnostics and the software environment for reproducibility.
write.csv(
    fit_summary,
    file.path(output_dir, "fit_summary.csv"),
    row.names = FALSE
)

writeLines(
    capture.output(sessionInfo()),
    file.path(output_dir, "r_session_info.txt")
)