import json
nb=json.load(open('notebooks/data_exploration.ipynb',encoding='utf-8'))
print('cells',len(nb['cells']))
errors=0
for i,c in enumerate(nb['cells']):
    if c['cell_type']!='code': continue
    out=c.get('outputs',[])
    ec=c.get('execution_count')
    errs=[o for o in out if o.get('output_type')=='error']
    imgs=sum(1 for o in out if o.get('output_type')=='display_data' or o.get('output_type')=='execute_result')
    texts=sum(1 for o in out if o.get('output_type')=='stream')
    print(i,'exec',ec,'outputs',len(out),'errors',len(errs),'rich',imgs,'stream',texts)
    if errs: errors+=1; print(errs[0].get('ename'),errs[0].get('evalue'))
print('total errors',errors)
