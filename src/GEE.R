# Fit the reference GEEs or a time.exch design for notebook 04b.
# Baseline: Rscript --vanilla GEE.R MODELING_DIR OUTPUT_DIR
# Search: Rscript --vanilla GEE.R --cv FITTING.csv EVALUATION.csv OUTPUT_DIR
# Final fit: Rscript --vanilla GEE.R --refit FITTING.csv OUTPUT_DIR
library(multgee)

args <- commandArgs(trailingOnly = TRUE)
cv_mode <- length(args) == 4L && args[1] == "--cv"
refit_mode <- length(args) == 3L && args[1] == "--refit"
baseline_mode <- length(args) == 2L && !(args[1] %in% c("--cv", "--refit"))
if (cv_mode) {
    train <- read.csv(args[2], check.names = FALSE)
    evaluation <- read.csv(args[3], check.names = FALSE)
    output_dir <- args[4]
} else if (refit_mode) {
    train <- read.csv(args[2], check.names = FALSE)
    output_dir <- args[3]
} else if (baseline_mode) {
    inputs <- read.csv(file.path(args[1], "statistical_inputs.csv"), check.names = FALSE)
    train <- inputs[inputs$split == "train", ]
    evaluation <- inputs[inputs$split == "validation", ]
    output_dir <- args[2]
} else {
    stop("Use GEE.R MODELING_DIR OUTPUT_DIR or GEE.R --cv FITTING.csv EVALUATION.csv OUTPUT_DIR or GEE.R --refit FITTING.csv OUTPUT_DIR.")
}

id_cols <- c("encounter_id", "patient_nbr")
metadata_cols <- c(id_cols, "readmitted", "split", "cv_fold", "fold")

stopifnot(
    nrow(train) > 0L, !anyDuplicated(names(train)),
    all(c(id_cols, "readmitted") %in% names(train)),
    !anyNA(train[, id_cols]), !anyDuplicated(train$encounter_id),
    setequal(train$readmitted, c(0, 1, 2))
)
features <- setdiff(names(train), metadata_cols)
stopifnot(length(features) > 0L, !("(Intercept)" %in% features))
if (!refit_mode) {
    stopifnot(
        nrow(evaluation) > 0L, !anyDuplicated(names(evaluation)), all(id_cols %in% names(evaluation)),
        !anyNA(evaluation[, id_cols]), !anyDuplicated(evaluation$encounter_id),
        identical(features, setdiff(names(evaluation), metadata_cols))
    )
}
if (cv_mode) {
    stopifnot(
        !any(evaluation$patient_nbr %in% train$patient_nbr),
        !any(evaluation$encounter_id %in% train$encounter_id)
    )
}

# The occasion counter restarts for each patient in encounter-ID order.
train <- train[order(train$patient_nbr, train$encounter_id), ]
patient <- train$patient_nbr
occasion <- sequence(rle(patient)$lengths)

x_train <- train[, features, drop = FALSE]
stopifnot(all(vapply(x_train, is.numeric, logical(1))), all(is.finite(as.matrix(x_train))))

# Use formula-safe names and keep the original labels for reporting.
r_names <- make.names(features, unique = TRUE)
names(x_train) <- r_names

# The last factor level is the reference for the two multinomial contrasts.
x_train$readmitted <- factor(train$readmitted, levels = c(0, 1, 2))
model_formula <- reformulate(r_names, response = "readmitted")
train_design <- model.matrix(model_formula, x_train)
if (!refit_mode) {
    x_evaluation <- evaluation[, features, drop = FALSE]
    stopifnot(all(vapply(x_evaluation, is.numeric, logical(1))), all(is.finite(as.matrix(x_evaluation))))
    names(x_evaluation) <- r_names
    evaluation_design <- model.matrix(delete.response(terms(model_formula)), x_evaluation)
    stopifnot(identical(colnames(train_design), colnames(evaluation_design)))
}

feature_names <- c("(Intercept)", features)
p <- length(feature_names)
expected_coefficients <- c("beta10", paste0(r_names, ":1"), "beta20", paste0(r_names, ":2"))

control <- LORgee_control(tolerance = 1e-6, maxiter = 60, TRACE = baseline_mode)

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

models <- if (baseline_mode) c("independence", "time.exch") else "time.exch"
start <- NULL
if (baseline_mode) {
    # The reference independence fit starts from the fitting prevalences.
    counts <- table(x_train$readmitted)
    start <- numeric(2 * p)
    start[1] <- log(counts[1] / counts[3])
    start[p + 1] <- log(counts[2] / counts[3])
}
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
stopifnot(dir.exists(output_dir))

fit_rows <- list()
baseline_fits <- list()
baseline_predictions <- list()

for (model in models) {
    summary <- data.frame(
        model = model, converged = FALSE, iterations = NA_integer_,
        criterion = NA_real_, elapsed_seconds = NA_real_, status = "not_attempted",
        warnings = "", error = ""
    )
    warnings <- character()
    set.seed(42)
    started <- proc.time()[["elapsed"]]
    result <- tryCatch(
        withCallingHandlers({
            fit <- nomLORgee(
                formula = model_formula, data = x_train, id = patient, repeated = occasion,
                LORstr = model, bstart = start, control = control
            )
            convergence <- fit$convergence
            summary$converged <- isTRUE(convergence$conv)
            if (length(convergence$niter) == 1L) summary$iterations <- convergence$niter
            if (length(convergence$criterion) == 1L) summary$criterion <- convergence$criterion

            if (summary$converged) {
                beta <- coef(fit)
                stopifnot(identical(names(beta), expected_coefficients), all(is.finite(beta)))
                stopifnot(max(abs(fitted(fit) - predict_probabilities(fit, train_design))) < 1e-8)
                if (!refit_mode) {
                    probabilities <- predict_probabilities(fit, evaluation_design)
                    stopifnot(
                        all(is.finite(probabilities)),
                        all(abs(rowSums(probabilities) - 1) < 1e-12)
                    )
                    predictions <- cbind(evaluation[, id_cols], probabilities)
                }
                summary$status <- "success"
            } else {
                summary$status <- "non_converged"
            }
        }, warning = function(warning) {
            warnings <<- c(warnings, conditionMessage(warning))
            invokeRestart("muffleWarning")
        }),
        error = identity
    )
    summary$elapsed_seconds <- proc.time()[["elapsed"]] - started
    summary$warnings <- paste(unique(warnings), collapse = " | ")
    if (inherits(result, "error")) {
        summary$status <- "error"
        summary$error <- conditionMessage(result)
    }
    fit_rows[[model]] <- summary

    if (baseline_mode) {
        if (summary$status != "success") {
            print(summary)
            stop("The baseline fits are incomplete. See the fit diagnostics above.")
        }
        baseline_fits[[model]] <- fit
        baseline_predictions[[model]] <- predictions
        # The reference time.exch fit starts from successful independence coefficients.
        start <- coef(fit)
    }
}

fit_summary <- do.call(rbind, fit_rows)
print(fit_summary)
summary_path <- file.path(output_dir, "fit_summary.csv")
if (cv_mode) {
    # Publish the summary last so Python can recover a finished fit on resume.
    if (fit_summary$status == "success") {
        temporary_predictions <- tempfile(tmpdir = output_dir)
        write.csv(predictions, temporary_predictions, row.names = FALSE)
        stopifnot(file.rename(temporary_predictions, file.path(output_dir, "predictions.csv")))
    }
    temporary_summary <- tempfile(tmpdir = output_dir)
    write.csv(fit_summary, temporary_summary, row.names = FALSE)
    stopifnot(file.rename(temporary_summary, summary_path))
} else if (refit_mode) {
    if (fit_summary$status == "success") {
        saveRDS(fit, file.path(output_dir, "model_time.exch.rds"))
        write.csv(extract_coefficients(fit), file.path(output_dir, "coefficients_time.exch.csv"), row.names = FALSE)
    }
    write.csv(fit_summary, summary_path, row.names = FALSE)
} else {
    for (model in models) {
        fit <- baseline_fits[[model]]
        saveRDS(fit, file.path(output_dir, paste0("model_", model, ".rds")))
        write.csv(extract_coefficients(fit),
                  file.path(output_dir, paste0("coefficients_", model, ".csv")), row.names = FALSE)
        write.csv(baseline_predictions[[model]],
                  file.path(output_dir, paste0("validation_predictions_", model, ".csv")), row.names = FALSE)
    }
    write.csv(fit_summary[, c("model", "converged", "iterations", "criterion")],
              summary_path, row.names = FALSE)
}
writeLines(capture.output(sessionInfo()), file.path(output_dir, "r_session_info.txt"))
