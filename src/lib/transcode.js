/* Some browsers (and the built-in preview of some apps) cannot decode H.264/HEVC phone videos.
   When that happens the video is converted to WebM in the browser with ffmpeg (WebAssembly, loaded only on demand).
   Nothing is uploaded: the file stays on this device. */

/** True when this browser can show the video's frames. */
export function canDecode(file) {
  return new Promise((resolve) => {
    const v = document.createElement('video');
    const url = URL.createObjectURL(file);
    const done = (ok) => { URL.revokeObjectURL(url); v.removeAttribute('src'); v.load(); resolve(ok); };
    const timer = setTimeout(() => done(false), 8000);
    v.muted = true; v.preload = 'auto';
    v.onloadeddata = () => { clearTimeout(timer); done(v.videoWidth > 0 && v.videoHeight > 0); };
    v.onerror = () => { clearTimeout(timer); done(false); };
    v.src = url;
  });
}

let ffmpegP = null;
async function getFfmpeg() {
  if (!ffmpegP) {
    ffmpegP = (async () => {
      const { FFmpeg } = await import('@ffmpeg/ffmpeg');
      const ff = new FFmpeg();
      const blobUrl = async (url, type) => URL.createObjectURL(new Blob([await (await fetch(url)).arrayBuffer()], { type }));
      await ff.load({
        coreURL: await blobUrl('/wasm/ffmpeg/ffmpeg-core.js', 'text/javascript'),
        wasmURL: await blobUrl('/wasm/ffmpeg/ffmpeg-core.wasm', 'application/wasm'),
      });
      return ff;
    })().catch((e) => { ffmpegP = null; throw e; });
  }
  return ffmpegP;
}

/** Convert any video the browser cannot play into a small WebM (25 fps, at most 480 px high). */
export async function toWebm(file, onStatus) {
  onStatus?.('Preparing converter…');
  const ff = await getFfmpeg();
  const buf = new Uint8Array(await file.arrayBuffer());
  await ff.writeFile('in.bin', buf);
  onStatus?.('Converting video for this browser…');
  const code = await ff.exec(['-i', 'in.bin', '-an', '-vf', 'scale=-2:min(ih\\,480)', '-r', '25', '-c:v', 'libvpx', '-b:v', '1500k', '-deadline', 'realtime', '-cpu-used', '8', 'out.webm']);
  if (code !== 0) throw new Error('This video could not be converted (code ' + code + '). Try an MP4 (H.264) or WebM file.');
  const data = await ff.readFile('out.webm');
  await ff.deleteFile('in.bin').catch(() => {}); await ff.deleteFile('out.webm').catch(() => {});
  return new File([data], file.name.replace(/\.[^.]+$/, '') + '.webm', { type: 'video/webm' });
}
