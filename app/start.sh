#!/usr/bin/env bash
set -e

python3 -c "
import socket, threading, sys, time

def fwd(src, dst):
    try:
        while True:
            data = src.recv(8192)
            if not data:
                break
            dst.sendall(data)
    except Exception:
        pass
    finally:
        try: src.close()
        except: pass
        try: dst.close()
        except: pass

def serve(listen_port, target_port):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('0.0.0.0', listen_port))
    s.listen(64)
    while True:
        c, _ = s.accept()
        try:
            d = socket.create_connection(('127.0.0.1', target_port))
            threading.Thread(target=fwd, args=(c, d), daemon=True).start()
            threading.Thread(target=fwd, args=(d, c), daemon=True).start()
        except Exception:
            try: c.close()
            except: pass

# Wait up to 60s for Streamlit on 5000 to come up, then forward 5001 -> 5000
for _ in range(60):
    try:
        with socket.create_connection(('127.0.0.1', 5000), timeout=1):
            break
    except Exception:
        time.sleep(1)

threading.Thread(target=serve, args=(5001, 5000), daemon=True).start()
" &

exec streamlit run app/streamlit_app.py --server.port 5000 --server.address 0.0.0.0
