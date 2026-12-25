import sys,json,collections
for path in sys.argv[1:]:
 rows=list(map(json.loads,open(path)))
 assert len(rows)==len({(r['sha256'],r['seed'],r['rate'],r['method']) for r in rows})==1400
 assert set(collections.Counter(r['sha256'] for r in rows).values())=={28}
 print(path)
 for rate in [0,20,50,80]:
  for method in (['clean'] if not rate else ['masked','telea','ns']):
   a=[r for r in rows if r['rate']==rate and r['method']==method]
   assert len(a)==(150 if rate else 50)
   t,f,n=map(sum,zip(*(r['counts'].get('5',[0,0,0]) for r in a)))
   print(rate,method,t,f,n,round(2*t/(2*t+f+n),4))
