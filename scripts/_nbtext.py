import json
nb=json.load(open('notebooks/data_exploration.ipynb',encoding='utf-8'))
for i,c in enumerate(nb['cells']):
    if c['cell_type']!='code': continue
    print(f"\n===== cell {i} =====")
    for o in c.get('outputs',[]):
        if o.get('output_type')=='stream':
            print(''.join(o.get('text','')))
        elif o.get('output_type') in ('display_data','execute_result'):
            data=o.get('data',{})
            if 'text/plain' in data:
                txt=''.join(data['text/plain'])
                print(txt[:1500])
