"""Regenerate the dashboard screenshots and recordings without starting training."""

import argparse
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from io import BytesIO
from math import hypot, pi, remainder
from pathlib import Path
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright

from g1_odom import serve
from g1_odom.runtime import Odometry

ROOT = Path(__file__).resolve().parents[1]
TRAIL_PAGE = ROOT / 'ros2/legged_neural_odometry/src/trail.html'
FRAME_MS = 200


@contextmanager
def console_server():
    with ThreadingHTTPServer(('127.0.0.1', 0), serve.Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}'
        finally:
            serve.APP.stop()
            server.shutdown()
            thread.join()


def frame(page, *, full_page=False):
    with Image.open(BytesIO(page.screenshot(full_page=full_page, timeout=15000))) as image:
        image = image.convert('RGB')
        if image.width > 1080:
            image = image.resize((1080, round(image.height * 1080 / image.width)),
                                 Image.Resampling.LANCZOS)
        return image


def save_gif(path, frames):
    # A shared palette avoids color flicker and lets GIF encoding reuse unchanged pixels.
    samples = frames[::max(1, len(frames) // 5)]
    sheet = Image.new('RGB', (240, 320 * len(samples)))
    for i, sample in enumerate(samples):
        thumb = sample.copy()
        thumb.thumbnail((240, 320))
        sheet.paste(thumb, (0, i * 320))
    palette = sheet.quantize(colors=256)
    indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in frames]
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=FRAME_MS,
                    loop=0, optimize=True)
    with Image.open(path) as image:
        assert image.n_frames > 1, f'{path.name} is not animated'


def capture_console(page, url, out):
    page.set_viewport_size({'width': 1240, 'height': 1020})
    # MJPEG stays open; don't wait for the load event on the live console.
    page.goto(url + '/odometry', wait_until='domcontentloaded')
    page.locator('#start').click()
    page.wait_for_function("document.querySelector('#time').textContent !== '—'", timeout=30000)
    page.wait_for_function("document.querySelector('#frame').naturalWidth > 0", timeout=30000)
    page.locator('#vx').fill('0.4')
    frames = []
    for _ in range(35):
        frames.append(frame(page, full_page=True))
        page.wait_for_timeout(FRAME_MS)
    state = serve.APP.status()
    assert state['status'] == 'running'
    assert hypot(*state['track'][-1][:2]) > 0.5, 'Expected visible motion'
    page.screenshot(path=out / 'web_odometry.png', full_page=True)
    save_gif(out / 'web_odometry.gif', frames)
    page.locator('#stop').click()

    page.goto(url + '/training', wait_until='domcontentloaded')
    page.locator('#training').wait_for()
    assert serve.report_summary().get('datasets'), 'No evaluation report for the active model'
    page.locator('#report table').first.wait_for()
    page.screenshot(path=out / 'web_training.png', full_page=True)
    page.set_viewport_size({'width': 1240, 'height': 850})
    frames = [frame(page)] * 4
    end = page.evaluate('document.documentElement.scrollHeight - innerHeight')
    for i in range(1, 15):
        page.evaluate('y => scrollTo(0, y)', end * i / 14)
        page.wait_for_timeout(40)
        frames.append(frame(page))
    frames.extend([frames[-1]] * 4)
    save_gif(out / 'web_training.gif', frames)


def trail_replay():
    """Expose Python estimator output in the dashboard's ROS 2 trail format."""
    from g1_odom.simulation import Simulation

    odom = Odometry()
    sim = Simulation(seed=723, imu_site=odom.metadata.get('imu_site', 'odom_imu'))
    points, speeds, snapshots = [], [], []
    total, previous, latest = 0.0, None, None
    for next_frame in range(0, 10400, FRAME_MS):
        while sim.data.time < next_frame / 1000:
            t = sim.data.time
            command = (0, 0, 0) if t < 1.5 else (.35, 0, .28)
            sim.step(command)
            if sim.fallen():
                raise RuntimeError(f'MuJoCo replay fell at {sim.data.time:.2f}s')
            row = odom.update(sim.observe(imu_yaw=True))
            if row is None:
                continue
            x, y, yaw = row['pose']
            t_ms = round(row['t'] * 1000)
            if previous is not None:
                total += hypot(x - previous[0], y - previous[1])
            previous = (x, y)
            if not points or (hypot(x - points[-1][0], y - points[-1][1]) >= .02
                              or abs(remainder(yaw - points[-1][2], 2 * pi)) >= pi / 90):
                quality = ('ok', 'warn', 'alarm').index(row['quality'])
                points.append([x, y, yaw, t_ms, quality, total])
            if not speeds or t_ms >= speeds[-1][0] + 100:
                speeds.append([t_ms, *row['velocity']])
            latest = row
        if latest is None:
            continue
        snapshots.append(dict(
            ready=True, epoch=0, full=True, cursor=max(points[-1][3], speeds[-1][0]),
            oldest_t=points[0][3], oldest_speed_t=speeds[0][0],
            quality=latest['quality'], pose=latest['pose'], velocity=latest['velocity'],
            path_length=total, length_m=50, duration_s=120,
            points=points.copy(), speeds=speeds.copy(),
        ))
    assert len(snapshots) > 1 and total > .5, 'Expected a moving odometry replay'
    return snapshots


def capture_trail(page, url, out):
    page.set_viewport_size({'width': 1080, 'height': 880})
    page.route(url + '/trail-preview', lambda route: route.fulfill(
        body=TRAIL_PAGE.read_text(), content_type='text/html; charset=utf-8'))
    snapshots = trail_replay()
    index = 0
    page.route('**/api/trail?*', lambda route: route.fulfill(json=snapshots[index]))
    page.goto(url + '/trail-preview')
    tip = page.locator('#pose-tip')
    tip.wait_for()
    frames = []
    for index, snapshot in enumerate(snapshots):
        page.wait_for_function('expected => cur?.cursor === expected', arg=snapshot['cursor'])
        frames.append(frame(page))
    assert all(label in tip.inner_text() for label in ('x', 'y', 'yaw'))
    assert page.locator('#conn').inner_text() == 'Live'
    page.screenshot(path=out / 'ros2_trajectory.png', full_page=True)
    save_gif(out / 'ros2_trajectory.gif', frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/images')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = []
    with console_server() as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        capture_console(page, url, args.output)
        capture_trail(page, url, args.output)
        browser.close()
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
