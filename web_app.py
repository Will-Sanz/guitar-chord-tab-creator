"""Serve the upload-and-playback site locally. Run from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

from upload_tabs import CHORDS, FINGERINGS, HybridPredictor, ROOT, analyze_video, tab_text

MAX_BYTES = 256 * 1024 * 1024
STATIC = ROOT / 'web'


class Application:
    def __init__(self, work, model='hybrid'):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.jobs, self.lock = {}, threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.predictor = None
        self.model = model
        for path in self.work.iterdir():
            if path.is_dir() and re.fullmatch('[0-9a-f]{32}', path.name) and time.time() - path.stat().st_mtime > 86400:
                shutil.rmtree(path)

    def process(self, identity, roi):
        folder = self.work / identity
        try:
            with self.lock:
                self.jobs[identity].update(status='processing')
            if self.predictor is None:
                if self.model == 'eight':
                    from eight_chord_neural import Predictor
                    self.predictor = Predictor(ROOT / 'results/eight_chord_teachers_2026_11_09/finetuned.pt')
                else:
                    self.predictor = HybridPredictor()
            def progress(value):
                with self.lock:
                    self.jobs[identity]['progress'] = value
            result = analyze_video(folder / 'upload.video', roi, self.predictor, progress)
            (folder / 'result.json').write_text(json.dumps(result, allow_nan=False))
            with self.lock:
                self.jobs[identity].update(status='complete', progress=1., result=result)
        except Exception as error:
            with self.lock:
                self.jobs[identity].update(status='failed', error=str(error))
        finally:
            (folder / 'upload.video').unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        # Upload filenames and contents do not belong in access logs.
        pass

    def respond(self, status, data, content_type='application/json'):
        if content_type == 'application/json' and not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        elif isinstance(data, str):
            data = data.encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type + ('; charset=utf-8' if content_type.startswith('text/') or content_type == 'application/json' else ''))
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def trusted_request(self):
        expected = f'127.0.0.1:{self.server.server_port}'
        host = self.headers.get('Host', '')
        if host not in (expected, f'localhost:{self.server.server_port}'):
            self.respond(403, {'error': 'Use the local address printed by the server'})
            self.close_connection = True
            return False
        origin = self.headers.get('Origin')
        if origin and origin != 'http://' + host:
            self.respond(403, {'error': 'Cross-site requests are not allowed'})
            self.close_connection = True
            return False
        return True

    def do_GET(self):
        if not self.trusted_request():
            return
        path = urlsplit(self.path).path
        app = self.server.app
        if path == '/api/config':
            labels = ['C', 'G', 'D'] if app.model == 'hybrid' else list(CHORDS)
            return self.respond(200, {'labels': labels, 'fingerings': FINGERINGS, 'max_bytes': MAX_BYTES, 'model': app.model})
        if re.fullmatch('/api/jobs/[0-9a-f]{32}', path):
            with app.lock:
                job = app.jobs.get(path.rsplit('/', 1)[1])
                return self.respond(200 if job else 404, job or {'error': 'Job not found'})
        name = 'index.html' if path == '/' else path.removeprefix('/')
        known = {'index.html', 'upload.html', 'about.html', 'challenge.html', 'research.html', 'research-history.html',
                 'app.js', 'showcase.js', 'challenge.js', 'style.css', 'model.json', 'study.json',
                 'performance.js', 'performance.css', 'browser-core.mjs', 'fret-process.js', 'fret-process.css',
                 'studio-shell.css', 'studio-activities.css', 'studio-research.css', 'studio-room.webp',
                 'demo-media/hero.jpg', 'demo-media/manifest.json', 'demo-media/performance.json'}
        if name in known or re.fullmatch(r'demo-media/(take-0[1-5]|studio-e|performance)\.(jpg|mp4|vtt)', name):
            file = STATIC / name
            if file.is_file():
                return self.respond(200, file.read_bytes(), mimetypes.guess_type(name)[0] or 'application/octet-stream')
        self.respond(404, {'error': 'Not found'})

    def do_POST(self):
        if not self.trusted_request():
            return
        self.connection.settimeout(60)
        if self.headers.get('X-Tab-Request') != '1' or self.headers.get('Transfer-Encoding'):
            self.close_connection = True
            return self.respond(400, {'error': 'Unsupported upload request'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            path = urlsplit(self.path)
            limit = MAX_BYTES if path.path == '/api/jobs' else 1024 * 1024
            if not 0 < size <= limit:
                self.close_connection = True
                return self.respond(413, {'error': 'Upload is empty or exceeds the size limit'})
            app = self.server.app
            if path.path == '/api/jobs':
                from predict import crop_roi
                import numpy as np
                roi = [float(x) for x in parse_qs(path.query)['roi'][0].split(',')]
                if len(roi) != 4:
                    raise ValueError('Select the fretting-hand region first')
                crop_roi(np.zeros((100, 100, 3), np.uint8), roi)
                with app.lock:
                    if sum(j['status'] in ('uploading', 'queued', 'processing') for j in app.jobs.values()) >= 3:
                        self.close_connection = True
                        return self.respond(429, {'error': 'Three videos are already queued; wait for one to finish'})
                    identity = uuid.uuid4().hex
                    app.jobs[identity] = {'id': identity, 'status': 'uploading', 'progress': 0.}
                folder = app.work / identity
                folder.mkdir()
                try:
                    with (folder / 'upload.video').open('xb') as stream:
                        remaining = size
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError('Upload ended before the whole file arrived')
                            stream.write(chunk)
                            remaining -= len(chunk)
                    with app.lock:
                        app.jobs[identity]['status'] = 'queued'
                    app.pool.submit(app.process, identity, roi)
                except Exception:
                    with app.lock:
                        app.jobs[identity].update(status='failed', error='Upload interrupted')
                    shutil.rmtree(folder)
                    raise
                return self.respond(202, {'id': identity})
            if re.fullmatch('/api/jobs/[0-9a-f]{32}/export', path.path):
                identity = path.path.split('/')[3]
                payload = json.loads(self.rfile.read(size))
                with app.lock:
                    job = app.jobs.get(identity)
                    if not job or job['status'] != 'complete':
                        return self.respond(404, {'error': 'Completed video not found'})
                    duration = job['result']['duration']
                text = tab_text(payload['segments'], duration, payload.get('title', 'Guitar video'))
                return self.respond(200, text, 'text/plain')
            self.close_connection = True
            self.respond(404, {'error': 'Not found'})
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.close_connection = True
            self.respond(400, {'error': str(error)})
        except (OSError, TimeoutError):
            self.close_connection = True
            self.respond(400, {'error': 'The upload was interrupted. Please try again.'})


def make_server(port=5810, work=ROOT / 'scratch/web_uploads', model='hybrid'):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.app = Application(work, model)
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5810)
    parser.add_argument('--model', choices=('hybrid', 'eight'), default='hybrid')
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error('Run web_app.py from the repository root')
    server = make_server(args.port, model=args.model)
    print(f'Guitar tabs: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.app.pool.shutdown(wait=True)
