#!/usr/bin/env Rscript
# Fit the distributed-lag models and participant bootstraps for 03-mood_recovery.py.
# Run from the repo root with Rscript mood_recovery_helpers/recovery_fir_backend.R model_input.csv output.csv seeds.csv
# seeds.csv contains replicate,seed; replicate=-1 requests the original-data fit.
# Each completed fit is saved by atomic replacement, permitting checkpointed restarts
# without allowing an interrupted CSV write to masquerade as a completed fit.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
  stop("Expected MODEL_INPUT.csv OUTPUT.csv SEED_CSV.csv", call. = FALSE)
}
for (key in c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")) {
  do.call(Sys.setenv, setNames(list("1"), key))
}
suppressPackageStartupMessages(library(lme4))

data <- read.csv(args[1], check.names = FALSE, stringsAsFactors = FALSE)
jobs <- read.csv(args[3], check.names = FALSE, stringsAsFactors = FALSE)
if (!all(c("sub", "mood_rating") %in% names(data))) stop("Missing outcome or subject column")
predictors <- setdiff(names(data), c("sub", "mood_rating"))
pattern <- "^(small_loss|small_win|big_loss|big_win)_(amt|bin)_lag([0-9]|1[0-5])$"
if (length(predictors) != 64L || anyDuplicated(names(data)) ||
    !all(grepl(pattern, predictors))) stop("Expected exactly 64 named FIR predictors")
kind <- unique(sub("^.*_(amt|bin)_lag[0-9]+$", "\\1", predictors))
expected <- unlist(lapply(c("small_loss", "small_win", "big_loss", "big_win"),
                         function(event) paste0(event, "_", kind, "_lag", 0:15)))
if (length(kind) != 1L || !setequal(predictors, expected)) stop("Incomplete or mixed FIR basis")
if (!all(c("replicate", "seed") %in% names(jobs)) || anyDuplicated(jobs$replicate)) {
  stop("Seed table requires unique replicate IDs and seed values")
}
if (any(!is.finite(jobs$seed)) || any(jobs$seed != floor(jobs$seed)) ||
    any(jobs$seed < 0 | jobs$seed > .Machine$integer.max) ||
    any(!is.finite(jobs$replicate)) || any(jobs$replicate != floor(jobs$replicate)) ||
    any(jobs$replicate < -1)) stop("Invalid replicate or seed")
numeric_columns <- c("mood_rating", predictors)
if (anyNA(data$sub) || any(data$sub == "") ||
    !all(vapply(data[numeric_columns], is.numeric, logical(1))) ||
    any(!is.finite(as.matrix(data[numeric_columns])))) stop("Nonfinite model input")
if (length(unique(data$sub)) < 2L) stop("At least two participants are required")

formula <- as.formula(paste("mood_rating ~", paste(predictors, collapse = " + "), "+ (1 | sub)"))
# A rank-deficient replicate is a failed fit, never a silently reduced model.
control <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 4e5),
                       check.rankX = "stop.deficient")
blocks <- split(seq_len(nrow(data)), as.character(data$sub))
versions <- list(R_version = R.version.string, lme4_version = as.character(packageVersion("lme4")))

make_row <- function(replicate, seed) {
  row <- list(replicate = replicate, seed = seed, ok = FALSE, error = "", warnings = "",
              converged = FALSE, singular = NA, optimizer_code = NA_character_,
              max_abs_gradient = NA_real_, n_rows = NA_integer_, n_subjects = NA_integer_,
              n_unique_source_subjects = NA_integer_, elapsed_seconds = NA_real_,
              sigma = NA_real_, random_intercept_sd = NA_real_, intercept = NA_real_)
  for (term in predictors) row[[term]] <- NA_real_
  c(row, versions)
}

fit_one <- function(replicate, seed) {
  started <- proc.time()[["elapsed"]]
  row <- make_row(replicate, seed)
  conditions <- character()
  tryCatch({
    # Each draw retains an entire sequence. Repeated draws receive new IDs so the
    # mixed model treats them as separate sampled clusters rather than collapsing them.
    if (replicate == -1L) {
      sampled <- data
      sampled$sub <- factor(sampled$sub)
      row$n_unique_source_subjects <- length(blocks)
    } else {
      set.seed(as.integer(seed), kind = "Mersenne-Twister", normal.kind = "Inversion",
               sample.kind = "Rejection")
      draw <- sample.int(length(blocks), length(blocks), replace = TRUE)
      row$n_unique_source_subjects <- length(unique(draw))
      rows <- unlist(blocks[draw], use.names = FALSE)
      sampled <- data[rows, , drop = FALSE]
      sampled$sub <- factor(rep(seq_along(draw), lengths(blocks[draw])))
    }
    row$n_rows <- nrow(sampled)
    row$n_subjects <- nlevels(sampled$sub)
    model <- withCallingHandlers(
      lmer(formula, data = sampled, REML = TRUE, control = control),
      warning = function(w) {
        conditions <<- c(conditions, conditionMessage(w))
        invokeRestart("muffleWarning")
      },
      message = function(m) {
        conditions <<- c(conditions, conditionMessage(m))
        invokeRestart("muffleMessage")
      })
    estimates <- fixef(model, add.dropped = TRUE)
    if (!all(c("(Intercept)", predictors) %in% names(estimates)) ||
        any(!is.finite(estimates))) stop("Missing or nonfinite fixed-effect estimates")
    opt <- model@optinfo
    code <- unlist(opt$conv$opt)
    convergence_messages <- unlist(opt$conv$lme4$messages)
    conditions <- c(conditions, convergence_messages)
    # A random-intercept variance at zero is recorded as singularity, rather than
    # automatically being declared optimizer failure.
    convergence_messages <- convergence_messages[
      !grepl("boundary \\(singular\\) fit", convergence_messages)]
    row$optimizer_code <- paste(code, collapse = ";")
    row$converged <- length(code) > 0L && all(code == 0) && length(convergence_messages) == 0L
    row$singular <- isSingular(model, tol = 1e-4)
    gradient <- opt$derivs$gradient
    if (length(gradient)) row$max_abs_gradient <- max(abs(gradient))
    row$sigma <- sigma(model)
    row$random_intercept_sd <- unname(attr(VarCorr(model)$sub, "stddev")[1])
    row$intercept <- unname(estimates["(Intercept)"])
    for (term in predictors) row[[term]] <- unname(estimates[term])
    row$ok <- TRUE
  }, error = function(e) {
    row$error <<- conditionMessage(e)
  })
  row$warnings <- paste(unique(trimws(conditions)), collapse = " | ")
  row$elapsed_seconds <- proc.time()[["elapsed"]] - started
  as.data.frame(row, check.names = FALSE, stringsAsFactors = FALSE)
}

output <- args[2]
dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
completed <- NULL
if (file.exists(output) && file.info(output)$size > 0L) {
  completed <- read.csv(output, check.names = FALSE, stringsAsFactors = FALSE)
  if (!identical(names(completed), names(make_row(-1L, 0L))) || anyDuplicated(completed$replicate)) {
    stop("Existing checkpoint has incompatible columns or duplicate replicate IDs")
  }
  matching <- match(completed$replicate, jobs$replicate)
  if (anyNA(matching) || any(completed$seed != jobs$seed[matching])) {
    stop("Existing checkpoint does not match the supplied seed table")
  }
  jobs <- jobs[!jobs$replicate %in% completed$replicate, , drop = FALSE]
}

save_checkpoint <- function(checkpoint, path) {
  temporary <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path))
  on.exit(unlink(temporary), add = TRUE)
  write.table(checkpoint, temporary, sep = ",", row.names = FALSE, col.names = TRUE,
              quote = TRUE, qmethod = "double", na = "NA")
  # Same-directory rename exposes either the old complete checkpoint or the new one.
  # If replacement is unsupported, fail safely and retain the existing checkpoint.
  if (!file.rename(temporary, path)) stop("Atomic checkpoint replacement failed: ", path)
}

for (i in seq_len(nrow(jobs))) {
  row <- fit_one(jobs$replicate[i], jobs$seed[i])
  completed <- rbind(completed, row)
  save_checkpoint(completed, output)
  cat(sprintf("replicate=%s ok=%s converged=%s\n", row$replicate, row$ok, row$converged))
  flush(stdout())
}
