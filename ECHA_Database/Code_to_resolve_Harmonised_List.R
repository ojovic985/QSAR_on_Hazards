
A<-read.csv("CAS_to_CID_without_duplicated_rows.csv")
B<-read.csv("CIDSMI_frstfew_Indep_vars.csv")
AB<-merge(A,B,by="CID")

library(readxl)

C<-read_excel("Harmonised_List_2026-07-29 09_00_12.xlsx",sheet=1)
D <- C[C$`CAS number` == "-", ]
E <- C[C$`CAS number` != "-", ]

write.csv(D, "Miss_Harmonised_List_of_Missing_CAS.csv", row.names = FALSE)

E_unique<-E[!duplicated(E$`CAS number`), ]




ABE<-merge(AB,E,by="CAS number")

ABE<-merge(AB,E_unique,by="CAS number")

ABE_unique<-ABE[!duplicated(ABE$`CAS number`), ]

N_ABE<- anti_join(E_unique, AB, by = "CAS number")

N_ABE_unique<-N_ABE[!duplicated(N_ABE$`CAS number`), ]

write.csv(ABE_unique,"Curated_1_Harmonised_List.csv",row.names=FALSE)
write.csv(N_ABE_unique,"Missing_CID_Harmonised_List.csv",row.names=FALSE)

F<- read.csv("For_Curating_2_Missing_CID_Harmonised_List.csv")

F_unique<- F[!duplicated(F$`CAS`), ]

colnames(F_unique)[2]<-"CAS number"

F_unique<-F_unique[,-1]

N_ABE_unique_F<-merge(N_ABE_unique,F_unique,by="CAS number")

> write.csv(N_ABE_unique_F,"Curated_2_Missing_CID_Harmonised_List.csv",row.names=FALSE)





### Merging after extracting codes ####

A1<-read.csv("Curated_1_Harmonised_List.csv")
A2<-read.csv("Curated_2_Missing_CID_Harmonised_List.csv")
A3<-read.csv("Curated_3_M_CID_Harmonised_List.csv")

colnames(A3)[8] <-"CAS.number"
A3_2<-A3[,colnames(A2)]
A2_new<-rbind(A2,A3_2)
A1_new<-A1[,-c(3,4,5,7,8,9,10,11,12,13,14)]
A2_new_2<-A2_new[,colnames(A1_new)]
A_merged<-rbind(A1_new,A2_new_2)

write.csv(A_merged,"Curated_merged_step_1_Harmonised_List.csv")










