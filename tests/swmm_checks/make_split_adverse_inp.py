import sys
routing, case = sys.argv[1], sys.argv[2]
# J1 receives 10 L/s; two outlets: C2 (low, to O2) and C1 (offset 2.9 m higher, to O1), like OK0451.
# 'adverse': single conduit whose outlet invert is above its inlet.
junc = "J1 230.0 5 0 0 0\n"
if case == "split":
    outf = "O1 229.0 FREE NO\nO2 226.0 FREE NO\n"
    cond = "C1 J1 O1 17 0.013 2.9 0 0 0\nC2 J1 O2 22 0.013 0 0 0 0\n"
    xs = "C1 CIRCULAR 0.6 0 0 0 1\nC2 CIRCULAR 1.05 0 0 0 1\n"
else:
    outf = "O1 230.5 FREE NO\n"
    cond = "C1 J1 O1 50 0.013 0 0 0 0\n"
    xs = "C1 CIRCULAR 0.6 0 0 0 1\n"
print(f"""[OPTIONS]
FLOW_UNITS LPS
FLOW_ROUTING {routing}
START_DATE 01/01/2020
START_TIME 00:00:00
REPORT_START_DATE 01/01/2020
REPORT_START_TIME 00:00:00
END_DATE 01/01/2020
END_TIME 06:00:00
REPORT_STEP 00:01:00
ROUTING_STEP 5
[JUNCTIONS]
{junc}[OUTFALLS]
{outf}[CONDUITS]
{cond}[XSECTIONS]
{xs}[INFLOWS]
J1 FLOW "" FLOW 1.0 1.0 10
""")
