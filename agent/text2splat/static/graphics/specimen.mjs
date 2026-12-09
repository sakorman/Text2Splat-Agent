// A hand-defined fluted ceramic form for the idle viewport.
const TAU = Math.PI * 2;
const elevation = 0.16;

// Cross-section from the foot to the rolled lip, then down the inner wall.
const profile = [
  [0, .24], [.025, .26], [.055, .25], [.12, .32], [.23, .45],
  [.38, .52], [.51, .505], [.65, .43], [.77, .295], [.855, .205],
  [.92, .193], [.967, .205], [.98, .234], [1, .228], [1.003, .202],
  [.974, .182], [.94, .172], [.87, .169], [.82, .14], [.81, 0],
];

function surface(height, radius, angle) {
  const flute = Math.sin(Math.PI * Math.min(height, 1)) ** .8;
  const twist = Math.cos(18 * angle - 9 * height);
  const r = radius * (1 + .052 * flute * twist);
  return [r * Math.cos(angle), (height - .5) * 1.5, r * Math.sin(angle)];
}

function makePottery() {
  const faces = [];
  const sectors = 144;
  for (let band = 1; band < profile.length; band++) {
    const [h0, r0] = profile[band - 1], [h1, r1] = profile[band];
    const rings = Math.max(1, Math.ceil(Math.abs(h1 - h0) * 48));
    // Interpolate the belly and shoulder smoothly, keeping the foot and lip edges crisp.
    const smooth = band >= 4 && band <= 10;
    const [prevH, prevR] = profile[Math.max(0, band - 2)];
    const [nextH, nextR] = profile[Math.min(profile.length - 1, band + 1)];
    function point(i, j) {
      const t = i / rings;
      let radius = r0 + (r1 - r0) * t;
      if (smooth) {
        const startSlope = (r1 - prevR) / (h1 - prevH) * (h1 - h0);
        const endSlope = (nextR - r0) / (nextH - h0) * (h1 - h0);
        radius += t * (1 - t) * ((1 - t) * (startSlope - r1 + r0) + t * (r1 - r0 - endSlope));
      }
      return surface(h0 + (h1 - h0) * t, radius, TAU * j / sectors);
    }
    for (let i = 0; i < rings; i++) {
      for (let j = 0; j < sectors; j++) {
        const a = point(i, j), b = point(i + 1, j), c = point(i + 1, j + 1), d = point(i, j + 1);
        const u = b.map((v, k) => v - a[k]), v = d.map((n, k) => n - a[k]);
        const cross = [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]];
        const length = Math.hypot(...cross) || 1;
        faces.push({ points: [a,b,c,d], normal: cross.map(n => n / length), interior: band >= 15 });
      }
    }
  }
  return faces;
}

export function mountSpecimen(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const faces = makePottery();
  let yaw = .18, lastX = null, frame;
  function draw() {
    frame = null;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const scale = Math.min(w * .48, h * .46, 255);
    const cx = w / 2, cy = h * .46, base = cy + .75 * scale;
    ctx.save();
    ctx.translate(cx, base);
    ctx.scale(scale, scale * .22);
    // A subtle turntable ring and ticks rotate with yaw so drag/key motion is unmistakable.
    ctx.lineWidth = .003;
    ctx.strokeStyle = "rgba(206,207,218,.12)";
    ctx.beginPath();
    for (let i = -9; i <= 9; i++) {
      const shift = i * .48;
      ctx.moveTo(shift - 3, -3); ctx.lineTo(shift + 3, 3);
      ctx.moveTo(shift + 3, -3); ctx.lineTo(shift - 3, 3);
    }
    ctx.stroke();
    ctx.strokeStyle = "rgba(255,194,144,.22)";
    ctx.lineWidth = .006;
    ctx.beginPath();
    ctx.arc(0, 0, .74, 0, TAU);
    for (let k = 0; k < 12; k++) {
      const a = yaw + (TAU * k) / 12;
      const inner = k % 3 === 0 ? .64 : .69;
      ctx.moveTo(Math.cos(a) * inner, Math.sin(a) * inner);
      ctx.lineTo(Math.cos(a) * .74, Math.sin(a) * .74);
    }
    ctx.stroke();
    const shadow = ctx.createRadialGradient(0, 0, .12, 0, 0, .82);
    shadow.addColorStop(0, "rgba(10,8,10,.78)");
    shadow.addColorStop(1, "rgba(12,10,12,0)");
    ctx.fillStyle = shadow;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();

    const cos = Math.cos(yaw), sin = Math.sin(yaw);
    const visible = [];
    for (const face of faces) {
      const [nx, ny, nz] = face.normal;
      const x = nx*cos - nz*sin, z = nx*sin + nz*cos;
      if (z + ny * elevation <= 0) continue;
      const points = face.points.map(([px, py, pz]) => {
        const depth = px*sin + pz*cos;
        return [cx + (px*cos - pz*sin)*scale, cy - (py - depth*elevation)*scale, depth + elevation*py];
      });
      const diffuse = Math.max(0, -.50*x + .65*ny + .565*z);
      const sheen = Math.max(0, -.29*x + .46*ny + .839*z) ** 18;
      const light = (face.interior ? .23 : .38) + .60 * diffuse;
      const color = [229, 164, 113].map(channel => Math.min(255, Math.round(channel*light + 41*sheen)));
      visible.push({points, depth: (points[0][2] + points[2][2]) / 2, color: 'rgb(' + color.join(',') + ')'});
    }
    visible.sort((a,b) => a.depth - b.depth);
    ctx.lineWidth = .65;
    for (const {points, color} of visible) {
      ctx.fillStyle = ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(points[0][0], points[0][1]);
      for (const [x,y] of points.slice(1)) ctx.lineTo(x,y);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }
  function redraw() {
    if (frame == null) frame = requestAnimationFrame(draw);
  }
  new ResizeObserver(redraw).observe(canvas);
  canvas.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    lastX = event.clientX;
  });
  canvas.addEventListener("pointermove", event => {
    if (lastX == null || !canvas.hasPointerCapture(event.pointerId)) return;
    yaw += (event.clientX - lastX) * .012;
    lastX = event.clientX;
    redraw();
  });
  canvas.addEventListener("lostpointercapture", () => { lastX = null; });
  canvas.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    yaw += event.key === "ArrowLeft" ? -.15 : .15;
    redraw();
  });
}
