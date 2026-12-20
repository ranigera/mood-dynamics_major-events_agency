#!/usr/bin/env Rscript
# Fit training and held-out group profiles for cross-validation of 03-mood_recovery.py.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=4L) stop('Expected INPUT MEMBERSHIPS JOBS OUTPUT_DIRECTORY')
for (key in c('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')) {
  do.call(Sys.setenv,setNames(list('1'),key))
}
suppressPackageStartupMessages(library(lme4))
data <- read.csv(args[1],check.names=FALSE,stringsAsFactors=FALSE)
membership <- read.csv(args[2],colClasses=c(sub='character'))
jobs <- read.csv(args[3],stringsAsFactors=FALSE)
predictors <- setdiff(names(data),c('sub','mood_rating'))
expected <- unlist(lapply(c('small_loss','small_win','big_loss','big_win'),
                         function(event) paste0(event,'_amt_lag',0:15)))
stopifnot(length(predictors)==64L,setequal(predictors,expected),
          all(is.finite(as.matrix(data[c('mood_rating',predictors)]))))
formula <- as.formula(paste('mood_rating ~',paste(predictors,collapse=' + '),'+ (1 | sub)'))
control <- lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=4e5),check.rankX='stop.deficient')
dir.create(args[4],recursive=TRUE,showWarnings=FALSE)
for (i in seq_len(nrow(jobs))) {
  job <- jobs[i,]
  output <- file.path(args[4],paste0(job$fit_id,'.csv'))
  if (file.exists(output)) next
  members <- membership[membership$repetition==job$repetition,,drop=FALSE]
  stopifnot(!anyDuplicated(members$sub),setequal(members$sub,as.character(unique(data$sub))))
  test <- members$sub[members$fold==job$fold]
  selected <- if (job$role=='train') setdiff(members$sub,test) else test
  stopifnot(job$role %in% c('train','test'),length(selected)>=2L)
  subset <- data[as.character(data$sub) %in% selected,,drop=FALSE]
  subset$sub <- factor(subset$sub)
  stopifnot(nlevels(subset$sub)==length(selected),
            if (job$role=='train') !any(as.character(subset$sub) %in% test) else all(as.character(subset$sub) %in% test))
  started <- proc.time()[['elapsed']]
  row <- list(fit_id=job$fit_id,repetition=job$repetition,fold=job$fold,role=job$role,
              ok=FALSE,converged=FALSE,error='',warnings='',singular=NA,
              n_subjects=nlevels(subset$sub),n_rows=nrow(subset),intercept=NA_real_,
              optimizer_used='bobyqa',optimizer_retry=FALSE,
              max_abs_gradient=NA_real_,elapsed_seconds=NA_real_,
              R_version=R.version.string,lme4_version=as.character(packageVersion('lme4')))
  for (term in predictors) {row[[term]] <- NA_real_;row[[paste0('se_',term)]] <- NA_real_}
  conditions <- character()
  tryCatch({
    model <- withCallingHandlers(lmer(formula,data=subset,REML=TRUE,control=control),
      warning=function(w) {conditions <<- c(conditions,conditionMessage(w));invokeRestart('muffleWarning')},
      message=function(m) {conditions <<- c(conditions,conditionMessage(m));invokeRestart('muffleMessage')})
    initial_code <- unlist(model@optinfo$conv$opt)
    initial_messages <- unlist(model@optinfo$conv$lme4$messages)
    initial_messages <- initial_messages[!grepl('boundary \\(singular\\) fit',initial_messages)]
    if (!length(initial_code) || any(initial_code!=0) || length(initial_messages)) {
      # Same data/formula/REML likelihood; numerical fallback, not an exclusion.
      conditions <- c(conditions,paste('Initial bobyqa code:',paste(initial_code,collapse=';')),initial_messages)
      fallback <- lmerControl(optimizer='nloptwrap',optCtrl=list(maxeval=4e5),check.rankX='stop.deficient')
      model <- withCallingHandlers(lmer(formula,data=subset,REML=TRUE,control=fallback),
        warning=function(w) {conditions <<- c(conditions,conditionMessage(w));invokeRestart('muffleWarning')},
        message=function(m) {conditions <<- c(conditions,conditionMessage(m));invokeRestart('muffleMessage')})
      row$optimizer_used <- 'nloptwrap'
      row$optimizer_retry <- TRUE
    }
    coefficients <- fixef(model,add.dropped=TRUE)
    stopifnot(all(is.finite(coefficients)),all(predictors %in% names(coefficients)))
    standard_errors <- sqrt(diag(as.matrix(vcov(model))))
    messages <- unlist(model@optinfo$conv$lme4$messages)
    conditions <- c(conditions,messages)
    messages <- messages[!grepl('boundary \\(singular\\) fit',messages)]
    code <- unlist(model@optinfo$conv$opt)
    row$converged <- length(code)>0L && all(code==0) && length(messages)==0L
    row$singular <- isSingular(model,tol=1e-4)
    gradient <- model@optinfo$derivs$gradient
    if (length(gradient)) row$max_abs_gradient <- max(abs(gradient))
    row$intercept <- unname(coefficients['(Intercept)'])
    for (term in predictors) {
      row[[term]] <- unname(coefficients[term])
      row[[paste0('se_',term)]] <- unname(standard_errors[term])
    }
    row$ok <- TRUE
  },error=function(e) row$error <<- conditionMessage(e))
  row$warnings <- paste(unique(trimws(conditions)),collapse=' | ')
  row$elapsed_seconds <- proc.time()[['elapsed']]-started
  temporary <- tempfile(pattern='.group_',tmpdir=args[4])
  write.csv(as.data.frame(row,check.names=FALSE),temporary,row.names=FALSE,na='NA')
  if (!file.rename(temporary,output)) stop('Cannot save group checkpoint')
  cat(sprintf('%s ok=%s converged=%s seconds=%.2f\n',job$fit_id,row$ok,row$converged,row$elapsed_seconds))
  flush(stdout())
}
