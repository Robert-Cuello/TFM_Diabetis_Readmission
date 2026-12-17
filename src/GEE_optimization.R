# 1. Load data
args <- commandArgs(trailingOnly = TRUE)

cv_mode <- args[1] == "--cv"
refit_mode <- args[1] == "--refit"

stopifnot(
    (cv_mode && length(args) == 4L) ||
    (refit_mode && length(args) == 3L)
)

output_dir <- if (cv_mode) args[4] else args[3]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (cv_mode) {
    # A new attempt must not expose results from an earlier fit on failure.
    previous <- file.path(output_dir, c("fit_summary.csv", "predictions.csv"))
    stopifnot(unlink(previous) == 0L)
} else if (file.exists(file.path(output_dir, "model_time.exch.rds"))) {
    stop("A fitted model already exists in ", output_dir, ".")
}

library(multgee)

train <- read.csv(args[2], check.names = FALSE)
if (cv_mode) {
    evaluation <- read.csv(args[3], check.names = FALSE)
}


# 2. Prepare the model design
id_cols <- c("encounter_id", "patient_nbr")
metadata_cols <- c(id_cols, "readmitted", "split", "cv_fold", "fold")

features <- setdiff(names(train), metadata_cols)

train <- train[order(train$patient_nbr, train$encounter_id), ]

patient <- train$patient_nbr
occasion <- sequence(rle(patient)$lengths)

x_train <- train[, features, drop = FALSE]

r_names <- make.names(features, unique = TRUE)
names(x_train) <- r_names

x_train$readmitted <- factor(
    train$readmitted,
    levels = c(0, 1, 2)
)

model_formula <- reformulate(r_names, response = "readmitted")
train_design <- model.matrix(model_formula, x_train)

feature_names <- c("(Intercept)", features)
p <- length(feature_names)

stopifnot(all(is.finite(train_design)))

if (cv_mode) {
    stopifnot(
        identical(features, setdiff(names(evaluation), metadata_cols)),
        !any(evaluation$patient_nbr %in% train$patient_nbr)
    )

    x_evaluation <- evaluation[, features, drop = FALSE]
    names(x_evaluation) <- r_names

    evaluation_design <- model.matrix(
        delete.response(terms(model_formula)),
        x_evaluation
    )

    stopifnot(
        identical(colnames(train_design), colnames(evaluation_design)),
        all(is.finite(evaluation_design))
    )
}


# 3. Probability prediction
predict_probabilities <- function(fit, design) {

    beta_matrix <- matrix(coef(fit), ncol = 2)

    logits <- cbind(design %*% beta_matrix, 0)

    shifted <- sweep(logits, 1, apply(logits, 1, max), "-")
    exp_logits <- exp(shifted)

    probabilities <- exp_logits / rowSums(exp_logits)

    colnames(probabilities) <- c("prob_0", "prob_1", "prob_2")

    return(probabilities)
}


# 4. Fit the GEE
control <- LORgee_control(
    tolerance = 1e-6,
    maxiter = 60,
    TRACE = FALSE
)

fit_summary <- data.frame(
    model = "time.exch",
    converged = FALSE,
    iterations = NA_integer_,
    criterion = NA_real_,
    elapsed_seconds = NA_real_,
    status = "not_attempted",
    warnings = "",
    error = ""
)

fit_warnings <- character()

expected_coefficients <- c(
    "beta10", paste0(r_names, ":1"),
    "beta20", paste0(r_names, ":2")
)

set.seed(42)
started <- proc.time()[["elapsed"]]

result <- tryCatch(
    withCallingHandlers({

        fit <- nomLORgee(
            formula = model_formula,
            data = x_train,
            id = patient,
            repeated = occasion,
            LORstr = "time.exch",
            bstart = NULL,
            control = control
        )

        convergence <- fit$convergence

        fit_summary$converged <- isTRUE(convergence$conv)

        if (length(convergence$niter) == 1L) {
            fit_summary$iterations <- convergence$niter
        }

        if (length(convergence$criterion) == 1L) {
            fit_summary$criterion <- convergence$criterion
        }

        if (fit_summary$converged) {

            stopifnot(
                identical(names(coef(fit)), expected_coefficients),
                all(is.finite(coef(fit))),
                max(abs(
                    fitted(fit) -
                    predict_probabilities(fit, train_design)
                )) < 1e-8
            )

            if (cv_mode) {
                probabilities <- predict_probabilities(
                    fit, evaluation_design
                )

                stopifnot(
                    all(is.finite(probabilities)),
                    all(abs(rowSums(probabilities) - 1) < 1e-12)
                )

                predictions <- cbind(
                    evaluation[, id_cols],
                    probabilities
                )
            }

            fit_summary$status <- "success"

        } else {
            fit_summary$status <- "non_converged"
        }

    }, warning = function(w) {
        fit_warnings <<- c(fit_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
    }),
    error = identity
)

fit_summary$elapsed_seconds <- proc.time()[["elapsed"]] - started
fit_summary$warnings <- paste(unique(fit_warnings), collapse = " | ")

if (inherits(result, "error")) {
    fit_summary$status <- "error"
    fit_summary$error <- conditionMessage(result)
}


# 5. Save results
if (fit_summary$status == "success") {

    if (cv_mode) {

        write.csv(
            predictions,
            file.path(output_dir, "predictions.csv"),
            row.names = FALSE
        )

    } else {

        estimates <- coef(fit)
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

        saveRDS(
            fit,
            file.path(output_dir, "model_time.exch.rds")
        )

        write.csv(
            coefficients,
            file.path(output_dir, "coefficients_time.exch.csv"),
            row.names = FALSE
        )
    }
}

writeLines(
    capture.output(sessionInfo()),
    file.path(output_dir, "r_session_info.txt")
)

# Publish the fit summary after saving the results.
temporary_summary <- tempfile(tmpdir = output_dir)

write.csv(fit_summary, temporary_summary, row.names = FALSE)

stopifnot(
    file.rename(
        temporary_summary,
        file.path(output_dir, "fit_summary.csv")
    )
)

print(fit_summary)
