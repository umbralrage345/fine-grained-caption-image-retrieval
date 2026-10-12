import sys, time, urllib.request
sys.path.insert(0, '.')
from app import Retrieval, build_ui

engine = Retrieval('demo_assets', 'g_global', 'l2_weighted')

queries = ['a man riding a bicycle', 'two people standing next to a car']
for q in queries:
    base, main, heat = engine.run(q)
    print(f'Query: "{q}"')
    print(f'   Baseline top-1 label: {base[0][1]}, size: {base[0][0].size}')
    print(f'   Ours top-1 label:     {main[0][1]}, size: {main[0][0].size}')
    print(f'   Heatmap output:       size={heat.size}, mode={heat.mode}')

demo = build_ui(engine)
demo.launch(server_port=7865, prevent_thread_lock=True)
time.sleep(2)
resp = urllib.request.urlopen('http://127.0.0.1:7865', timeout=5)
print('Gradio Server HTTP Response on port 7865:', resp.status)
demo.close()
print('Gradio Server Closed Cleanly.')
