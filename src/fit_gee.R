# Fit the nominal GEE models from the frozen notebook 03 design.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript --vanilla src/fit_gee.R <modeling directory> <output directory>")
}

modeling_dir <- args[1L]
output_dir <- args[2L]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
if (!requireNamespace("multgee", quietly = TRUE)) {
  stop("Install multgee from CRAN in the R library used by Rscript.")
}

train <- read.csv(file.path(modeling_dir, "X_train.csv"), check.names = FALSE)
validation <- read.csv(file.path(modeling_dir, "X_validation.csv"), check.names = FALSE)
metadata <- read.csv(file.path(modeling_dir, "full_metadata.csv"))
train_meta <- metadata[metadata$split == "train", ]
validation_meta <- metadata[metadata$split == "validation", c("encounter_id", "patient_nbr")]
stopifnot(
  identical(train$encounter_id, train_meta$encounter_id),
  identical(validation$encounter_id, validation_meta$encounter_id),
  !anyDuplicated(train$encounter_id), !anyDuplicated(validation$encounter_id),
  identical(names(train), names(validation)),
  !any(train_meta$patient_nbr %in% validation_meta$patient_nbr)
)

features <- setdiff(names(train), "encounter_id")
r_names <- make.names(features, unique = TRUE)
x_train <- train[, features, drop = FALSE]
x_validation <- validation[, features, drop = FALSE]
names(x_train) <- names(x_validation) <- r_names
stopifnot(length(features) == 94L, all(is.finite(as.matrix(x_train))),
          all(is.finite(as.matrix(x_validation))))

# The chronological assumption concerns only the order within a patient.
order_train <- order(train_meta$patient_nbr, train_meta$encounter_id)
x_train <- x_train[order_train, , drop = FALSE]
patient <- train_meta$patient_nbr[order_train]
occasion <- sequence(rle(patient)$lengths)
x_train$readmitted <- factor(train_meta$readmitted[order_train], levels = 0:2)
model_formula <- reformulate(r_names, response = "readmitted")
validation_design <- model.matrix(delete.response(terms(model_formula)), x_validation)
train_design <- model.matrix(model_formula, x_train)
feature_names <- c("(Intercept)", features)
p <- length(feature_names)
stopifnot(identical(colnames(train_design), colnames(validation_design)), p == 95L,
          qr(train_design)$rank == p, all(table(x_train$readmitted) > 0))
write.csv(data.frame(feature = feature_names, r_feature = colnames(train_design)),
          file.path(output_dir, "feature_names.csv"), row.names = FALSE)

# nomLORgee stores the two contrasts as consecutive blocks, with class 2 last.
expected_coefficients <- c("beta10", paste0(r_names, ":1"), "beta20", paste0(r_names, ":2"))
predict_probabilities <- function(fit, design) {
  beta <- coef(fit)
  stopifnot(identical(names(beta), expected_coefficients))
  logits <- cbind(design %*% matrix(beta, ncol = 2L), 0)
  shifted <- sweep(logits, 1L, apply(logits, 1L, max), "-")
  probabilities <- exp(shifted) / rowSums(exp(shifted))
  colnames(probabilities) <- c("prob_0", "prob_1", "prob_2")
  stopifnot(all(is.finite(probabilities)), all(probabilities >= 0 & probabilities <= 1),
            max(abs(rowSums(probabilities) - 1)) < 1e-12)
  probabilities
}

packages <- c("multgee", "gnm", "VGAM", "Rcpp", "RcppArmadillo")
versions <- data.frame(
  package = c("R", packages),
  version = c(as.character(getRversion()), vapply(packages, function(p) {
    as.character(utils::packageVersion(p))
  }, character(1)))
)
write.csv(versions, file.path(output_dir, "r_versions.csv"), row.names = FALSE)

tolerance <- 1e-6
max_iterations <- 60L
fit_summary <- data.frame()

fit_gee <- function(structure, start) {
  cat("Fitting", structure, "on", nrow(x_train), "training encounters\n")
  flush.console()
  set.seed(42)
  fit_warnings <- character()
  elapsed <- system.time({
    fit <- tryCatch(
      withCallingHandlers(
        multgee::nomLORgee(
          model_formula, data = x_train, id = patient, repeated = occasion,
          LORstr = structure, bstart = start,
          control = multgee::LORgee_control(tolerance = tolerance, maxiter = max_iterations,
                                           TRACE = TRUE)
        ),
        warning = function(warning) {
          fit_warnings <<- c(fit_warnings, conditionMessage(warning))
          invokeRestart("muffleWarning")
        }
      ),
      error = function(error) error
    )
  })

  fit_returned <- !inherits(fit, "error")
  converged <- fit_returned && isTRUE(fit$convergence$conv)
  error_message <- if (fit_returned) "" else conditionMessage(fit)
  if (converged) {
    export_error <- tryCatch({
      standard_error <- sqrt(diag(vcov(fit)))
      stopifnot(fit$nobs == nrow(x_train), fit$max.id == length(unique(patient)),
                length(coef(fit)) == 2L * p, all(is.finite(standard_error)),
                all(is.finite(vcov(fit))))
      reconstructed <- predict_probabilities(fit, train_design)
      stopifnot(max(abs(fitted(fit) - reconstructed)) < 1e-8)
      probabilities <- predict_probabilities(fit, validation_design)
      coefficients <- data.frame(
        contrast = rep(c("0 vs 2", "1 vs 2"), each = p), feature = rep(feature_names, 2L),
        estimate = unname(coef(fit)), robust_se = unname(standard_error)
      )
      coefficients$ci_low <- coefficients$estimate - qnorm(.975) * coefficients$robust_se
      coefficients$ci_high <- coefficients$estimate + qnorm(.975) * coefficients$robust_se
      files <- function(prefix, suffix = ".csv") {
        file.path(output_dir, paste0(prefix, "_", structure, suffix))
      }
      write.csv(coefficients, files("coefficients"), row.names = FALSE)
      write.csv(vcov(fit), files("robust_covariance"))
      write.csv(cbind(validation_meta, probabilities), files("validation_predictions"),
                row.names = FALSE)
      saveRDS(fit, files("model", ".rds"))
      NULL
    }, error = function(error) error)
    if (inherits(export_error, "error")) {
      error_message <- conditionMessage(export_error)
      converged <- FALSE
    }
  }

  row <- data.frame(
    model = structure, converged = converged, iterations = if (fit_returned) fit$convergence$niter else NA,
    criterion = if (fit_returned) fit$convergence$criterion else NA,
    seconds = unname(elapsed["elapsed"]), warning_count = length(fit_warnings),
    warnings = paste(unique(fit_warnings), collapse = " | "), error = error_message,
    tolerance = tolerance, max_iterations = max_iterations, seed = 42
  )
  fit_summary <<- rbind(fit_summary, row)
  write.csv(fit_summary, file.path(output_dir, "fit_summary.csv"), row.names = FALSE)
  print(row, row.names = FALSE)
  flush.console()
  if (converged) fit else NULL
}

counts <- table(x_train$readmitted)
start <- numeric(2L * p)
start[c(1L, p + 1L)] <- log(counts[1:2] / as.numeric(counts[3L]))
independence <- fit_gee("independence", start)
if (is.null(independence)) stop("The independence fit did not pass. See fit_summary.csv.")
invisible(fit_gee("time.exch", coef(independence)))
