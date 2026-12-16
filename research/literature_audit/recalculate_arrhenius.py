"""Recalculate two published nitride conductivity extrapolations. No model fitting."""
import csv, math
R, T0, T = 8.314462618, 400.0, 298.15
# Schnick and Lücke, Solid State Ionics 38 (1990) 271–273, Table 1 and text.
# https://doi.org/10.1016/0167-2738(90)90432-Q
rows = [(149,'LiPN2',6.9e-7,58.9,2.16e-9),(153,'Li7PN4',1.7e-5,46.7,1.6e-7)]
with open('arrhenius_recalculation.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['source_row','formula','source_sigma_400K','Ea_kJ_mol','T_K','db_sigma','recalculated_sigma','relative_difference_pct','strict_external_approved'])
    for row,formula,sigma,E,db in rows:
        pred=sigma*T0/T*math.exp(-1000*E/R*(1/T-1/T0))
        w.writerow([row,formula,sigma,E,T,db,pred,100*(pred/db-1),False])
