// SPDX-License-Identifier: MIT
const $ = (id) => document.getElementById(id);
const W = .70, H = .56, FRAMES = 204;
const userView = new URLSearchParams(location.search).get("view");
let view = userView === "fusion" || userView === "live-fusion" ? "fusion" : "heightfield";
let exports, nx, ny, level, heights, fused, measured, visibility;
let presetTick = 0, playing = false, pointer = null, active = false, lastFrame = 0;
let tool = {x: 0, y: 0, z: 0};
let pauseNative = () => {};
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

const palette = [
  [-1, [38, 99, 133]], [-.40, [107, 163, 170]], [-.12, [187, 207, 195]],
  [0, [222, 204, 171]], [.38, [221, 155, 89]], [1, [153, 72, 45]],
];

function color(delta, lighting = 1, scale = .025) {
  const value = clamp(delta / scale, -1, 1);
  let hi = 1;
  while (hi < palette.length - 1 && value > palette[hi][0]) hi++;
  const [a, c] = palette[hi-1], [b, d] = palette[hi];
  const p = (value - a) / (b - a);
  const rgb = c.map((channel, i) => Math.round(clamp((channel + (d[i] - channel) * p) * lighting, 0, 255)));
  return "rgb(" + rgb.join(",") + ")";
}

function params(name, t) {
  let section = t, lane = 0, end = .60;
  if (name === "two") {
    if (t >= .5) { lane = 1; section = 2 * t - 1; }
    else section = 2 * t;
    end = .57;
  }
  const u = clamp((section - .10) / .78, 0, 1);
  const base = name === "two" ? (.22 + lane * .115) : .245;
  return {
    x: lane ? end - (end-.10)*u : .10 + (end-.10)*u,
    y: base + (name === "curve" ? .115 * Math.sin(u * Math.PI) :
      name === "straight" ? .070 * u : .033 * Math.sin(u * Math.PI)),
    plunge: Math.min(1, section / .10, (1-section) / .12),
  };
}

function getPose(tick) {
  const p = params($("preset").value, tick / FRAMES);
  const depth = Number($("depth").value) * .001;
  return {x: p.x, y: p.y, z: level + .034 - p.plunge * (.034 + depth)};
}

function integrate() {
  exports.integrate_depth($("occlusion").checked ? 1 : 0, Number($("memory").value));
}

function stepTo(next) {
  exports.soil_step(next.x, next.y, next.z);
  tool = next;
  integrate();
}

function changePlay(state) {
  playing = state;
  $("play").textContent = state ? "Pause" : "Play";
  $("play").setAttribute("aria-pressed", String(state));
  lastFrame = 0;
}

function reset(preview = false) {
  changePlay(false);
  active = false;
  presetTick = 0;
  tool = getPose(0);
  exports.reset(tool.x, tool.y);
  stepTo(tool);
  if (preview) {
    // Make the initial observation show a visible, reproducible cut.
    const previewTick = 130;
    for (let i = 1; i <= previewTick; i++) stepTo(getPose(i));
    presetTick = previewTick;
  }
  render();
}

function simulatePreset() {
  if (presetTick >= FRAMES) {
    changePlay(false);
    return;
  }
  presetTick++;
  stepTo(getPose(presetTick));
  render();
  if (presetTick >= FRAMES) changePlay(false);
}

function loop(time) {
  if (playing && time - lastFrame > 32) {
    lastFrame = time;
    simulatePreset();
  }
  if (active && pointer && time - lastFrame > 30) {
    lastFrame = time;
    stepTo(pointer);
    render();
  }
  requestAnimationFrame(loop);
}

function poly(ctx, points, fill, stroke) {
  ctx.beginPath();
  points.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.stroke(); }
}

function paintTerrain(canvas) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "#ecf0e7");
  bg.addColorStop(1, "#d9e1d5");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);
  const r = -.29, cos = Math.cos(r), sin = Math.sin(r), scale = w / .93;
  function project(x, y, z) {
    x -= W/2; y -= H/2;
    return [w*.5 + scale*(x*cos + y*sin), h*.55 + scale*.56*(-x*sin + y*cos) - scale*1.7*(z-level)];
  }
  const low = -.01, rim = level+.004;
  const corners = [[0,0], [W,0], [W,H], [0,H]];
  const quad = (z) => corners.map(([x,y]) => project(x,y,z));
  ctx.save();
  ctx.shadowColor = "#142d2944";
  ctx.shadowBlur = 22;
  ctx.shadowOffsetY = 17;
  poly(ctx, quad(low), "#374845");
  ctx.restore();

  function wall(a, b, color) {
    const start = corners[a], end = corners[b];
    poly(ctx, [project(...start,rim), project(...end,rim), project(...end,low), project(...start,low)], color, "#263e3b");
  }
  ctx.lineWidth = 1;
  wall(0, 1, "#617b70");
  wall(3, 0, "#4b665e");

  function edgeIndex(x, y) { return clamp(y,0,ny-1)*nx+clamp(x,0,nx-1); }
  const dx = W / nx, dy = H / ny;
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const p = x + y * nx, z = heights[p];
      const a = heights[edgeIndex(x+1,y)], b = heights[edgeIndex(x,y+1)], d = heights[edgeIndex(x+1,y+1)];
      const lighting = clamp(1 + (z-a)*6 + (z-b)*11, .72, 1.13);
      const c = color((z+a+b+d)/4-level, lighting);
      ctx.lineWidth = .48;
      poly(ctx, [project(x*dx,y*dy,z),project((x+1)*dx,y*dy,a),project((x+1)*dx,(y+1)*dy,d),project(x*dx,(y+1)*dy,b)], c, c);
    }
  }
  ctx.lineWidth = 1;
  wall(1, 2, "#506b61");
  wall(2, 3, "#324d48");

  const toolBase = project(tool.x, tool.y, tool.z+.003);
  const toolTop = project(tool.x, tool.y, tool.z+.086);
  const ground = project(tool.x, tool.y, level);
  ctx.strokeStyle = "#244a3c44";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.ellipse(ground[0]+4, ground[1]+3, 15, 6, -.3, 0, Math.PI*2);
  ctx.stroke();
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(...toolBase);
  ctx.lineTo(...toolTop);
  ctx.lineWidth = 12;
  ctx.strokeStyle = "#263d47";
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(toolBase[0]-2,toolBase[1]-5);
  ctx.lineTo(toolTop[0]-2,toolTop[1]+1);
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#93b1af";
  ctx.stroke();

  const a = project(tool.x, tool.y-.025, tool.z+.007);
  const b = project(tool.x, tool.y+.025, tool.z+.007);
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.lineWidth = 12;
  ctx.strokeStyle = "#193b3b";
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(a[0],a[1]-2);
  ctx.lineTo(b[0],b[1]-2);
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#a4c3b9";
  ctx.stroke();
}

function paintMap(canvas, values, shownX, shownY, baseline, {difference = null, mark = false, scale = .025} = {}) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#e7eae1";
  ctx.fillRect(0, 0, w, h);
  const margin = w * .072, availableWidth = w-2*margin;
  const mx = margin, my = h*.13;
  const dx = availableWidth / shownX, dy = (h-my*1.75) / shownY;
  for (let iy = 0; iy < shownY; iy++) {
    for (let ix = 0; ix < shownX; ix++) {
      const index = ix + iy * shownX;
      const value = values[index];
      const px = mx+ix*dx, py = my+(shownY-1-iy)*dy;
      if (value === null || !Number.isFinite(value) || value <= -0.9) {
        ctx.fillStyle = "#6c7473";
        ctx.fillRect(px,py,dx+.4,dy+.4);
        ctx.strokeStyle = "#c8d5d17d";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(px,py+dy); ctx.lineTo(px+dx,py); ctx.stroke();
        continue;
      }
      ctx.fillStyle = color(difference ? value-difference[index] : value-baseline, 1, scale);
      ctx.fillRect(px,py,dx+.4,dy+.4);
    }
  }
  ctx.strokeStyle = "#293e3b";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(mx-.5,my-.5,shownX*dx+1,shownY*dy+1);
  if (mark) {
    const sw = shownX * dx, sh = shownY * dy;
    const projectPath = ({x,y}) => [mx+x*sw/W,my+(1-y/H)*sh];
    const preset = $("preset").value;
    if (presetTick < FRAMES && !active) {
      ctx.strokeStyle = "#153c3e9e";
      ctx.lineWidth = 1.7;
      ctx.setLineDash([5,8]);
      ctx.beginPath();
      for (let i = 0; i <= 96; i++) {
        const [x,y] = projectPath(params(preset,i/96));
        if (i === 0 || (i === 48 && preset === "two")) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const [tx,ty] = projectPath(tool);
    ctx.beginPath();
    ctx.arc(tx,ty,7,0,Math.PI*2);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.strokeStyle = "#173a3f";
    ctx.lineWidth = 2.8;
    ctx.stroke();
  }
}

function render() {
  paintTerrain($("terrain"));
  const isFusion = view === "fusion", overlay = $("overlay").value;
  const field = isFusion ? (overlay === "depth" ? measured : fused) : heights;
  paintMap($("map"), field, nx, ny, level, {mark:true, difference: isFusion && overlay === "difference" ? heights : null,
    scale: isFusion && overlay === "difference" ? .010 : .025});
  let meanError = 0, known = 0, visible = 0, cut = 0, moved = 0;
  for (let i = 0; i < nx*ny; i++) {
    const removed = Math.max(level-heights[i],0);
    cut = Math.max(cut,removed);
    moved += removed * W * H / (nx*ny);
    visible += visibility[i];
    if (field[i] >= 0) { meanError += Math.abs(field[i]-heights[i]); known++; }
  }
  $("map-title").textContent = isFusion ? {fused:"Fused surface",depth:"Latest depth",difference:"Fusion error"}[overlay] : "Height-field observation";
  $("legend-left").textContent = isFusion && overlay === "difference" ? "−10 mm" : "−25 mm";
  $("legend-right").textContent = isFusion && overlay === "difference" ? "+10 mm" : "+25 mm";
  $("metric").textContent = isFusion ?
    "Visible " + Math.round(100*visible/(nx*ny)) + "% · " +
    (overlay === "depth" ? "depth" : "fusion") + " coverage " + Math.round(100*known/(nx*ny)) +
    "% · error " + (known ? (1000*meanError/known).toFixed(1) + " mm" : "—") :
    "Deepest cut " + Math.round(1000*cut) + " mm · displaced " + Math.round(1000000*moved) + " cm³";
}

function setView(next, replace = true) {
  if (next !== "native") pauseNative();
  view = next;
  const isFusion = view === "fusion", isNative = view === "native";
  $("live-demo").hidden = isNative;
  $("native-demo").hidden = !isNative;
  $("heightfield-view").setAttribute("aria-pressed", String(view === "heightfield"));
  $("fusion-view").setAttribute("aria-pressed", String(isFusion));
  if ($("native-view")) $("native-view").setAttribute("aria-pressed", String(isNative));
  $("fusion-controls").hidden = !isFusion;
  $("view-title").textContent = isNative ? "Native nvblox_next replay" : isFusion ? "Depth-fusion observation" : "Height-field observation";
  $("view-description").textContent = isNative ? "Compare the recorded soil height field with the native surfel reconstruction." : isFusion ?
    "Recover the surface from occluded overhead depth using a truncated signed-distance field (TSDF)." :
    "Read the simulated surface directly from every cell of the tray.";
  $("method").textContent = isFusion ?
    "The local WebAssembly proxy integrates synthetic orthographic depth into a voxel grid. Hatched cells lack measurements. Occluded cells can retain stale estimates until the tool moves. This proxy illustrates the proposed nvblox_next observation pipeline." :
    "The tray advances locally in WebAssembly using swept-tool displacement and slope relaxation. The cutter follows a preset or pointer path.";
  if (replace) {
    const url = new URL(location.href);
    url.searchParams.set("view",isFusion ? "live-fusion" : view);
    history.replaceState(null,"",url);
  }
  if (exports && !isNative) render();
}

function mousePose(event) {
  const rect = $("map").getBoundingClientRect();
  const x = clamp(((event.clientX-rect.left)/rect.width -.072)/.856, .05, .95);
  const y = clamp(1-((event.clientY-rect.top)/rect.height -.13)/.7725, .06, .94);
  return {x:x*W,y:y*H,z:level-.001*Number($("depth").value)};
}

function installControls() {
  $("heightfield-view").onclick = () => setView("heightfield");
  $("fusion-view").onclick = () => setView("fusion");
  $("play").onclick = () => {
    if (playing) { changePlay(false); return; }
    if (presetTick >= FRAMES) reset();
    changePlay(true);
  };
  $("reset").onclick = () => reset();
  $("step").onclick = () => { changePlay(false); simulatePreset(); };
  $("preset").onchange = () => reset();
  $("depth").oninput = () => { $("depth-value").textContent = $("depth").value + " mm"; };
  $("memory").oninput = () => {
    $("memory-value").textContent = $("memory").value + " updates";
    integrate();
    render();
  };
  $("overlay").onchange = render;
  $("occlusion").onchange = () => { integrate(); render(); };
  $("clear").onclick = () => { exports.clear_fusion(); integrate(); render(); };
  const map = $("map");
  map.onpointerdown = (event) => {
    if (event.button !== 0) return;
    changePlay(false);
    pointer = mousePose(event);
    // Move to the new touch point above the sand before applying cutter depth.
    stepTo({...tool, z:level+.03});
    stepTo({...pointer, z:level+.03});
    stepTo(pointer);
    active = true;
    map.setPointerCapture(event.pointerId);
    render();
  };
  map.onpointermove = (event) => { if (active) pointer = mousePose(event); };
  function lift() {
    if (!active) return;
    active = false;
    pointer = null;
    stepTo({...tool,z:level+.035});
    render();
  }
  map.onpointerup = lift;
  map.onpointercancel = lift;
  map.onlostpointercapture = lift;
}

async function addNativeReplay() {
  const source = document.querySelector('meta[name="native-replay"]')?.content;
  if (!source) return;
  const response = await fetch(new URL(source,import.meta.url));
  if (!response.ok) throw new Error("The native reconstruction recording is unavailable.");
  const native = await response.json();
  const [width,height] = native.grid;
  const frames = native.frames;
  if (!frames?.length || !Number.isInteger(width) || !Number.isInteger(height)) {
    throw new Error("The native reconstruction recording is invalid.");
  }
  const button = document.createElement("button");
  button.id = "native-view";
  button.type = "button";
  button.textContent = "nvblox_next replay";
  button.setAttribute("aria-pressed", "false");
  button.onclick = () => { changePlay(false); setView("native"); };
  document.querySelector(".view-controls").append(button);
  const frameSelector = $("native-frame");
  let nativeTimer = null;
  pauseNative = () => {
    if (nativeTimer !== null) clearInterval(nativeTimer);
    nativeTimer = null;
    $("native-play").textContent = "Play";
    $("native-play").setAttribute("aria-pressed", "false");
  };
  frameSelector.max = frames.length-1;
  frameSelector.value = frames.length-1;
  function drawNative() {
    const frame = frames[Number(frameSelector.value)], baseline = native.baseline ?? .052;
    paintMap($("native-truth"),frame.ground_truth_heights,width,height,baseline,{scale:.015});
    const layer = $("native-layer").value, canvas = $("native-mapped");
    if (layer === "surfels") {
      const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
      const [xmin,xmax,ymin,ymax] = native.bounds;
      const width = w*.856, height = h*.7725, origin = [w*.072,h*.13];
      ctx.fillStyle = "#e7eae1";
      ctx.fillRect(0,0,w,h);
      ctx.fillStyle = "#213934";
      ctx.fillRect(...origin,width,height);
      for (const [x,y,z] of frame.surfels) {
        const xx = origin[0] + (x-xmin)*width/(xmax-xmin);
        const yy = origin[1] + (1-(y-ymin)/(ymax-ymin))*height;
        ctx.fillStyle = color(z-baseline,1,.015);
        ctx.fillRect(xx-2.0,yy-2.0,4,4);
      }
    } else {
      const values = layer === "visible" ?
        frame.ground_truth_heights.map((height,index) => frame.observed[index] ? height : null) : frame.heights;
      paintMap(canvas,values,width,height,baseline,{scale:.015});
    }
    const percentage = Math.round(100*frame.observed.filter(Boolean).length/(width*height));
    $("native-value").textContent = frame.time_s.toFixed(2) + " s";
    $("native-metric").textContent = "Visible " + percentage + "% · " +
      frame.surfel_count.toLocaleString("en-US") + " surfels · error " +
      frame.mean_absolute_error_mm.toFixed(2) + " mm";
  }
  frameSelector.oninput = () => { pauseNative(); drawNative(); };
  $("native-layer").onchange = drawNative;
  $("native-play").onclick = () => {
    if (nativeTimer !== null) { pauseNative(); return; }
    if (Number(frameSelector.value) >= frames.length - 1) frameSelector.value = "0";
    $("native-play").textContent = "Pause";
    $("native-play").setAttribute("aria-pressed", "true");
    drawNative();
    nativeTimer = setInterval(() => {
      frameSelector.value = String(Number(frameSelector.value) + 1);
      drawNative();
      if (Number(frameSelector.value) >= frames.length - 1) pauseNative();
    }, 1000/native.sample_hz);
  };
  drawNative();
  if (userView === "native" || userView === "fusion") setView("native",false);
}

async function init() {
  const response = await fetch(new URL("soil.wasm", import.meta.url));
  if (!response.ok) throw new Error("The height-field module could not load.");
  const {instance} = await WebAssembly.instantiate(await response.arrayBuffer());
  exports = instance.exports;
  nx = exports.cols();
  ny = exports.rows();
  level = exports.base_level();
  const read = (name) => new Float32Array(exports.memory.buffer,exports[name](),nx*ny);
  heights = read("surface");
  fused = read("reconstruction");
  measured = read("measurement");
  visibility = read("visibility");
  installControls();
  setView(view,false);
  reset(true);
  requestAnimationFrame(loop);
  await addNativeReplay();
}

init().catch((error) => {
  $("fault").hidden = false;
  $("fault").textContent = error.message;
});
