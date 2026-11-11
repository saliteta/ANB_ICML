import sys, time, importlib.util, threading
spec = importlib.util.spec_from_file_location("anb_viewport", sys.argv[sys.argv.index("--") + 1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.register(); print("REGISTER OK")
import math
f = 1 / math.tan(0.35); n, fa = 0.1, 50.0
P = [f,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),2*fa*n/(n-fa), 0,0,-1,0]
V = [1,0,0,0, 0,0,1,0, 0,-1,0,-4, 0,0,0,1]       # camera at (0,-4,0) looking +y, z up
t = threading.Thread(target=m._client_loop, args=("localhost", 5577), daemon=True); t.start()
for k in range(3):
    m._state["req"] = {"w": 640, "h": 480, "view": V, "proj": P, "key": k}; m._state["new"] = False
    t0 = time.time(); m._state["req_event"].set()
    while not m._state["new"] and time.time() - t0 < 60: time.sleep(0.005)
    fr = m._state["frame"]
    print(f"FRAME {k}: {fr[0]}x{fr[1]}, server {m._state['ms']:.1f} ms, roundtrip {1000*(time.time()-t0):.1f} ms, "
          f"covered px {int((fr[2].reshape(-1,4)[:,3]>0).sum())}, err='{m._state['err']}'")
m._state["stop"] = True
