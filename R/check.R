# Second opinion on the scorecard: built again in R from the same loans, then watched year by year.
# Rscript R/check.R      (needs data/for_r.csv from: python -m losscurves.export)
suppressMessages(library(data.table))
d <- fread("data/for_r.csv", na.strings = "", showProgress = FALSE)
num <- c("GrossApproval", "guaranteed", "InitialInterestRate", "JobsSupported")
cat_ <- c("method", "FixedorVariableInterestInd", "sector", "franchise", "ProjectState", "BusinessType", "BusinessAge", "RevolverStatus")

auc <- function(p, y) { r <- frank(p); n1 <- sum(y); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }

# Stability: how far the scores of this year moved from the scores the model was built on. Above 0.25 is usually read as "different customers".
psi <- function(old, new) {
  cut_at <- unique(quantile(old, 0:10 / 10)); cut_at[1] <- -Inf; cut_at[length(cut_at)] <- Inf
  a <- pmax(prop.table(table(cut(old, cut_at))), 1e-4); b <- pmax(prop.table(table(cut(new, cut_at))), 1e-4)
  sum((b - a) * log(b / a))
}

# Weight of evidence: every band or category is replaced by the log odds of a loss in the older loans, pulled to the average when it is small.
woe <- function(train, test, v) {
  if (v %in% num) {
    cut_at <- unique(quantile(train[[v]], 0:10 / 10, na.rm = TRUE)); cut_at[1] <- -Inf; cut_at[length(cut_at)] <- Inf
    a <- as.character(cut(train[[v]], cut_at)); b <- as.character(cut(test[[v]], cut_at))
  } else { a <- as.character(train[[v]]); b <- as.character(test[[v]]) }
  a[is.na(a)] <- "none"; b[is.na(b)] <- "none"
  base <- mean(train$bad)
  w <- data.table(k = a, bad = train$bad)[, .(w = qlogis((sum(bad) + 100 * base) / (.N + 100)) - qlogis(base)), by = k]
  back <- function(x) { z <- w$w[match(x, w$k)]; z[is.na(z)] <- 0; z }
  list(back(a), back(b))
}

out <- rbindlist(lapply(2013:2022, function(year) {
  train <- d[vintage %between% c(year - 8, year - 4)]; test <- d[vintage == year]
  X <- list(); Z <- list()
  for (v in c(num, cat_)) { r <- woe(train, test, v); if (uniqueN(r[[1]]) > 1) { X[[v]] <- r[[1]]; Z[[v]] <- r[[2]] } }
  m <- glm.fit(cbind(1, do.call(cbind, X)), train$bad, family = binomial())
  p <- plogis(drop(cbind(1, do.call(cbind, Z)) %*% m$coefficients)); q <- m$fitted.values
  data.table(year, auc = round(auc(p, test$bad), 4), psi = round(psi(q, p), 3), expected = round(mean(p), 4), actual = round(mean(test$bad), 4))
}))
print(out)
fwrite(out, "results/check_r.csv")
