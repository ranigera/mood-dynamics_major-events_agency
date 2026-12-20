#!/usr/bin/env Rscript
# Fit the training model for each leave-one-participant-out split of 03-mood_recovery.py.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3L) stop('Expected INPUT.csv FOLDS.csv OUTPUT_DIRECTORY')
for (key in c('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')) {
  do.call(Sys.setenv, setNames(list('1'), key))
}
suppressPackageStartupMessages(library(lme4))
data <- read.csv(args[1], check.names=FALSE, stringsAsFactors=FALSE)
jobs <- read.csv(args[2], colClasses='character', check.names=FALSE)
predictors <- setdiff(names(data), c('sub','mood_rating'))
stopifnot(length(predictors)==64L, all(is.finite(as.matrix(data[c('mood_rating',predictors)]))))
expected <- unlist(lapply(c('small_loss','small_win','big_loss','big_win'),
                         function(event) paste0(event,'_amt_lag',0:15)))
stopifnot(setequal(predictors, expected), !anyDuplicated(jobs$sub),
          all(jobs$sub %in% as.character(data$sub)))
formula <- as.formula(paste('mood_rating ~',paste(predictors,collapse=' + '),'+ (1 | sub)'))
control <- lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=4e5),check.rankX='stop.deficient')
dir.create(args[3],recursive=TRUE,showWarnings=FALSE)
for (subject in jobs$sub) {
  output <- file.path(args[3],paste0('sub_',subject,'.csv'))
  if (file.exists(output)) next
  started <- proc.time()[['elapsed']]
  row <- list(heldout_sub=subject,ok=FALSE,converged=FALSE,error='',warnings='',
              singular=NA,optimizer_code='',max_abs_gradient=NA_real_,
              n_train_subjects=NA_integer_,n_train_rows=NA_integer_,n_test_rows=NA_integer_,
              elapsed_seconds=NA_real_,intercept=NA_real_,sigma=NA_real_,
              random_intercept_sd=NA_real_,R_version=R.version.string,
              lme4_version=as.character(packageVersion('lme4')))
  for (term in predictors) row[[term]] <- NA_real_
  conditions <- character()
  tryCatch({
    training <- data[as.character(data$sub)!=subject,,drop=FALSE]
    stopifnot(!subject %in% as.character(training$sub))
    training$sub <- factor(training$sub)
    row$n_train_subjects <- nlevels(training$sub)
    row$n_train_rows <- nrow(training)
    row$n_test_rows <- sum(as.character(data$sub)==subject)
    model <- withCallingHandlers(lmer(formula,data=training,REML=TRUE,control=control),
      warning=function(w) {conditions <<- c(conditions,conditionMessage(w)); invokeRestart('muffleWarning')},
      message=function(m) {conditions <<- c(conditions,conditionMessage(m)); invokeRestart('muffleMessage')})
    estimates <- fixef(model,add.dropped=TRUE)
    stopifnot(all(c('(Intercept)',predictors) %in% names(estimates)),all(is.finite(estimates)))
    opt <- model@optinfo
    code <- unlist(opt$conv$opt)
    messages <- unlist(opt$conv$lme4$messages)
    conditions <- c(conditions,messages)
    messages <- messages[!grepl('boundary \\(singular\\) fit',messages)]
    row$optimizer_code <- paste(code,collapse=';')
    row$converged <- length(code)>0L && all(code==0) && length(messages)==0L
    row$singular <- isSingular(model,tol=1e-4)
    if (length(opt$derivs$gradient)) row$max_abs_gradient <- max(abs(opt$derivs$gradient))
    row$intercept <- unname(estimates['(Intercept)'])
    row$sigma <- sigma(model)
    row$random_intercept_sd <- unname(attr(VarCorr(model)$sub,'stddev')[1])
    for (term in predictors) row[[term]] <- unname(estimates[term])
    row$ok <- TRUE
  },error=function(e) row$error <<- conditionMessage(e))
  row$warnings <- paste(unique(trimws(conditions)),collapse=' | ')
  row$elapsed_seconds <- proc.time()[['elapsed']]-started
  temporary <- tempfile(pattern='.fold_',tmpdir=args[3])
  write.csv(as.data.frame(row,check.names=FALSE),temporary,row.names=FALSE,na='NA')
  if (!file.rename(temporary,output)) stop('Cannot save fold checkpoint')
  cat(sprintf('heldout=%s ok=%s converged=%s seconds=%.2f\n',subject,row$ok,row$converged,row$elapsed_seconds))
  flush(stdout())
}
