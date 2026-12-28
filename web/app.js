// Images: ask once with a low threshold, then the slider filters in the browser.
// Videos: boxes are drawn into the clip by the server, so the slider re-sends it.
const $ = (id) => document.getElementById(id);
let image = null;   // the chosen picture
let boxes = [];     // all boxes returned for it
let latest = 0;     // ignore replies to older requests

function isVideo(file) {
  return file.type.startsWith("video/") || /\.(avi|mkv|mov|mp4|webm)$/i.test(file.name);
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").className = isError ? "error" : "";
}

async function post(url, file) {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(url, { method: "POST", body: form });
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    throw new Error(body?.detail || `The server answered with error ${response.status}.`);
  }
  return body;
}

function showImage() {
  const threshold = Number($("conf").value);
  const shown = boxes.filter((b) => b.score >= threshold);
  const canvas = $("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const g = canvas.getContext("2d");
  g.drawImage(image, 0, 0);
  g.lineWidth = Math.max(2, canvas.width / 320);
  g.strokeStyle = g.fillStyle = "#ff8c00";
  g.font = `${Math.max(12, canvas.width / 45)}px sans-serif`;
  for (const b of shown) {
    g.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    g.fillText(b.score.toFixed(2), b.x1, Math.max(b.y1 - 4, 14));
  }
  canvas.hidden = false;
  $("json").textContent = JSON.stringify(shown, null, 2);
  $("json").hidden = false;
  setStatus(shown.length ? `${shown.length} obstacle(s) found.` : "No obstacles at this confidence.");
}

async function run() {
  const file = $("file").files[0];
  if (!file) return;
  const request = ++latest;
  image = null;
  $("canvas").hidden = $("video").hidden = $("json").hidden = true;
  setStatus("Working… a video can take a minute.");
  try {
    if (isVideo(file)) {
      const result = await post(`/detect/video?conf=${$("conf").value}`, file);
      if (request !== latest) return;
      $("video").src = `data:${result.video_mime};base64,${result.annotated_video}`;
      $("video").hidden = false;
      $("json").textContent = JSON.stringify(result.frames);
      $("json").hidden = false;
      setStatus(`${result.frames.length} frames processed.`);
    } else {
      const result = await post("/detect?conf=0.05", file);
      const picture = new Image();
      picture.src = URL.createObjectURL(file);
      await picture.decode();
      if (request !== latest) return;
      image = picture;
      boxes = result.boxes;
      showImage();
    }
  } catch (error) {
    if (request === latest) setStatus(error.message, true);
  }
}

$("file").addEventListener("change", run);
$("conf").addEventListener("input", () => {
  $("confValue").textContent = Number($("conf").value).toFixed(2);
  if (image) showImage();
});
$("conf").addEventListener("change", () => {
  const file = $("file").files[0];
  if (file && isVideo(file)) run();
});
