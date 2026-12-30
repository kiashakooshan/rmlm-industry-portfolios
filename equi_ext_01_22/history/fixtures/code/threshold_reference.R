# Three small direct-input threshold calls; no order/coefficient/data model fits.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3L)
options(digits=17)
source(args[1])
dir.create(args[3],recursive=TRUE,showWarnings=FALSE)
for (name in c("threshold_zero_diagonal","threshold_tiny_diagonal","threshold_valid_small_diagonal")) {
  A <- as.matrix(read.csv(file.path(args[2],paste0(name,".csv"))))
  H <- matrix(0,nrow(A),ncol(A))
  for (m in seq_len(nrow(A))) for (i in setdiff(seq_len(nrow(A)),m)) {
    mid<-rep(0,nrow(A))
    for (k in setdiff(seq_len(nrow(A)),c(i,m)))
      mid[k]<-ifelse(A[i,k]*A[k,m]>0,A[i,k]*A[k,m]/A[k,k],0)
    H[i,m]<-max(mid,na.rm=TRUE)
  }
  weighted <- mwp_gr_eps(A,.1)
  diag(weighted)<-0
  write.table(H,file.path(args[3],paste0(name,"_H.csv")),sep=",",quote=FALSE,row.names=FALSE,col.names=FALSE)
  write.table(weighted,file.path(args[3],paste0(name,"_weighted.csv")),sep=",",quote=FALSE,row.names=FALSE,col.names=FALSE)
  cat(name,"H[1,3]",format(H[1,3],digits=17),"edges",sum(weighted>0),"\n")
}
write.csv(data.frame(R_version=as.character(getRversion()),source_md5=unname(tools::md5sum(args[1])),direct_threshold_calls=3,full_estimator_fits=0),file.path(args[3],"provenance.csv"),row.names=FALSE)
