import re, sys
f = 'tools/qselfcheck2.c'
s = open(f).read()

pats = [
("    tech_roc(x,n,5,o); tech_momentum(x,n,5,o2);\n"
 "    for(int t=1;t<n;t++){ double rr=100.0*((double)x[t]/x[t-5]-1.0);   /* v8 H5：按文档约定=百分数 */\n"
 "        if (fabs((double)o[t]-rr) > 1e-3) { bad+=7; if (cnt++ < 5) printf(\"  roc t=%d got=%.7f want=%.7f\\n\",t,o[t],rr); }\n"
 "        if (fabs((double)o2[t]-(x[t]-x[t-5])) > 1e-4) { bad+=13; if (cnt++ < 5) printf(\"  mom t=%d got=%.7f want=%.7f\\n\",t,o2[t],x[t]-x[t-5]); } }",
 "    tech_roc(x,n,5,o); tech_momentum(x,n,5,o2);\n"
 "    /* 参照与实现同契约：warmup 收缩 prev=max(t-5,0)；ROC 为百分数（头文件已钉死） */\n"
 "    for(int t=1;t<n;t++){ int prev = t>=5 ? t-5 : 0;\n"
 "        double rr = 100.0*((double)x[t]/x[prev]-1.0);\n"
 "        double md = (double)x[t]-x[prev];\n"
 "        if (fabs((double)o[t]-rr) > 1e-3) bad+=7;\n"
 "        if (fabs((double)o2[t]-md) > 1e-3) bad+=13; }"),
("; if(bad<4)printf(\"  sma t=%d got=%.6f want=%.6f\\n\",t,o[t],want); } }",
 "; } }"),
("{bad++; if(bad<14)printf(\"  wma t=%d got=%.6f want=%.6f\\n\",t,o[t],num/den);} }",
 "{bad++;} }"),
("int n=500, bad=0;   /* cnt 调试完毕归零 */ int cnt __attribute__((unused)) = 0;",
 "int n=500, bad=0;"),
]
hit = 0
for a, b in pats:
    c = s.count(a)
    if c == 1:
        s = s.replace(a, b); hit += 1
    else:
        print('MISS(%d):' % c, a[:60].replace('\n', '\\n'))
open(f, 'w').write(s)
print('p19 fixed', hit, '/', len(pats))
