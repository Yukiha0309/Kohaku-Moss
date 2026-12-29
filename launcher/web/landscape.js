// A deterministic panorama drawn at the display density. All coordinates are local.
function landscape(canvas, night) {
  const W = 1200,
    H = 320,
    d = 1.8;
  canvas.width = W * d;
  canvas.height = H * d;
  const g = canvas.getContext('2d');
  g.scale(d, d);
  let seed = 6583;
  function rnd() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  const color = (a, b) => (night ? b : a);
  function grad(x, y, X, Y, cols) {
    let c = g.createLinearGradient(x, y, X, Y);
    cols.forEach((v, i) => c.addColorStop(i / (cols.length - 1), v));
    return c;
  }
  function rect(x, y, w, h, c) {
    g.fillStyle = c;
    g.fillRect(x, y, w, h);
  }
  function path(pts, c, stroke = 0) {
    g.beginPath();
    for (let [x, y] of pts) g.lineTo(x, y);
    if (stroke) {
      g.strokeStyle = c;
      g.lineWidth = stroke;
      g.stroke();
    } else {
      g.closePath();
      g.fillStyle = c;
      g.fill();
    }
  }
  function circle(x, y, r, c) {
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fillStyle = c;
    g.fill();
  }
  const sky = night ? ['#122538', '#285072', '#607c92', '#e09076'] : ['#83cfcf', '#badfda', '#f9ead0', '#ffd7ae'];
  rect(0, 0, W, 229, grad(0, 0, 0, 231, sky));
  let halo = g.createRadialGradient(863, 91, 25, 863, 91, 205);
  halo.addColorStop(0, color('#ffedbbd8', '#fffbd838'));
  halo.addColorStop(1, '#fff7cb00');
  rect(640, 0, 460, 230, halo);
  if (night) {
    for (let i = 0; i < 140; i++) circle(395 + rnd() * 800, rnd() * 135, 0.21 + rnd() * 0.83, '#fffdeb9b');
  }
  circle(863, 91, 39, color('#fff5d0', '#fff7da'));
  if (night) circle(855, 99, 1.4, '#d7dab9');
  function cloud(x, y, w, alpha) {
    g.globalAlpha = alpha;
    for (let j = 0; j < 14; j++) {
      let l = x + rnd() * w * 0.7;
      let a = grad(l, 0, l + w * 0.5, 0, ['#ffffff00', color('#fff7e6', '#8ea8bd'), '#ffffff00']);
      rect(l, y + rnd() * 9, w * 0.5, rnd() * 3, a);
    }
    g.globalAlpha = 1;
  }
  for (let i = 0; i < 18; i++) cloud(300 + rnd() * 900, 20 + rnd() * 127, 55 + 160 * rnd(), 0.15);
  function rough(points, factor) {
    let out = [points[0]];
    function divide(a, b) {
      let [x, y] = a,
        [u, v] = b;
      if (Math.abs(u - x) + Math.abs(v - y) < 3) {
        out.push(b);
        return;
      }
      let m = [(x + u) / 2, (y + v) / 2 + (rnd() - 0.5) * Math.hypot(u - x, v - y) * factor];
      divide(a, m);
      divide(m, b);
    }
    for (let i = 1; i < points.length; i++) divide(points[i - 1], points[i]);
    return out;
  }
  function ridge(pts, top, bot, fac = 0.17, bottom = 225) {
    let r = rough(pts, fac);
    path([...r, [W, bottom], [0, bottom]], grad(0, Math.min(...pts.map((t) => t[1])), 0, bottom, [top, bot]));
    return r;
  }
  const snow = color('#f0f2df', '#a8c1d0'),
    ice = color('#bedcd7', '#5e829b');
  ridge(
    [
      [0, 162],
      [440, 108],
      [566, 150],
      [657, 96],
      [712, 115],
      [775, 79],
      [849, 141],
      [903, 122],
      [950, 139],
      [1065, 67],
      [1200, 98],
    ],
    color('#7aafb4', '#4b6a88'),
    color('#fff3d7', '#b3999a'),
    0.24,
  );
  function peak(x, y, w, base, shadow, lit) {
    const left = rough(
      [
        [x - w, y + base],
        [x - 0.57 * w, y + 0.47 * base],
        [x - 0.37 * w, y + 0.44 * base],
        [x, y],
      ],
      0.21,
    );
    const right = rough(
      [
        [x, y],
        [x + w * 0.28, y + base * 0.29],
        [x + 0.49 * w, y + base * 0.34],
        [x + w, y + base],
      ],
      0.2,
    );
    let cut = rough(
      [
        [x, y],
        [x - 0.09 * w, y + 0.31 * base],
        [x + 0.14 * w, y + 0.72 * base],
        [x - 0.13 * w, y + base],
      ],
      0.17,
    );
    path([...left, ...right], grad(0, y, 0, y + base, [shadow, color('#b3d4ca', '#51718a')]));
    path([...left, ...cut], grad(0, y, 0, y + base, [lit, color('#c7d9c5', '#7590a5')]));
    for (let side of [-1, 1]) {
      let edge = side === -1 ? [...left].reverse() : right;
      for (let j = 0; j < 90; j++) {
        let idx = Math.floor(rnd() * edge.length * 0.58);
        let [a, b] = edge[idx],
          [m, n] = edge[Math.min(edge.length - 1, idx + Math.round(rnd() * 7) + 2)];
        let l = (rnd() * 0.23 + 0.06) * base;
        g.globalAlpha = 0.24 + rnd() * 0.48;
        path(
          [
            [a, b],
            [m, n],
            [a + side * l * 0.75, b + l],
            [a + side * l * 0.27, b + l * 0.56],
          ],
          side > 0 ? ice : snow,
        );
      }
      g.globalAlpha = 1;
    }
    path(
      [
        ...left.slice(-Math.floor(left.length * 0.28)),
        ...right.slice(0, Math.floor(right.length * 0.13)),
        ...rough(
          [
            [x + w * 0.13, y + base * 0.18],
            [x + 0.032 * w, y + base * 0.105],
            [x - 0.09 * w, y + base * 0.28],
            [x - 0.09 * w, y + base * 0.16],
            [x - 0.2 * w, y + 0.275 * base],
            [x - 0.186 * w, y + base * 0.19],
          ],
          0.18,
        ),
      ],
      snow,
    );
  }
  peak(1092, 40, 224, 167, color('#356781', '#243e60'), color('#71a4ac', '#466283'));
  peak(689, 61, 209, 151, color('#448595', '#1b3957'), color('#80b3b3', '#3b6079'));
  peak(986, 60, 193, 140, color('#327780', '#203956'), color('#6ba5ac', '#426382'));
  ridge(
    [
      [0, 167],
      [405, 100],
      [472, 139],
      [532, 124],
      [627, 166],
      [717, 151],
      [780, 183],
      [879, 154],
      [915, 167],
      [1059, 111],
      [1160, 100],
      [1200, 54],
    ],
    color('#417f81', '#213f59'),
    color('#afcfc1', '#617589'),
  );
  rect(380, 153, W, 72, grad(0, 153, 0, 225, night ? ['#53698100', '#be999073'] : ['#ffe6bf00', '#ffefd289']));
  function pine(x, b, h, c) {
    let w = 0.19 * h;
    rect(x - 0.018 * h, b - h, 0.036 * h, h, c);
    let pts = [[x, b - h]];
    for (let side of [1, -1]) {
      let q = [];
      for (let i = 1; i <= 13; i++) {
        let y = b - h + (i * h) / 14;
        let s = (w * side * i) / 13;
        q.push(
          [x + s * 0.44, y - h * 0.095],
          [x + s * (0.74 + rnd() * 0.48), y],
          [x + s * 0.64, y - h * 0.009],
          [x + s * 1.02, y + h * 0.02],
        );
      }
      pts.push(...(side > 0 ? q : q.reverse()));
    }
    path(pts, c);
  }
  function trees(pts, c, max) {
    let r = ridge(pts, c, c, 0.11);
    for (let [x, y] of r) if (x > 295) pine(x, y + 2, max * (0.21 + 0.79 * rnd()), c);
  }
  trees(
    [
      [0, 189],
      [470, 134],
      [604, 194],
      [691, 180],
      [836, 213],
      [895, 196],
      [1039, 155],
      [1160, 121],
      [1200, 102],
    ],
    color('#488b86', '#234457'),
    11,
  );
  trees(
    [
      [0, 210],
      [442, 150],
      [547, 177],
      [612, 214],
      [742, 208],
      [878, 224],
      [952, 199],
      [1012, 195],
      [1127, 156],
      [1200, 150],
    ],
    color('#286d6d', '#142e44'),
    19,
  );
  // Reflect the shore and break it up into narrow horizontal highlights.
  rect(
    0,
    225,
    W,
    96,
    grad(0, 225, 0, 320, night ? ['#aa9894', '#3a657a', '#193343'] : ['#a8cbc0', '#6cbabc', '#2d878f']),
  );
  g.globalAlpha = 0.4;
  for (let j = 0; j < 95; j++)
    g.drawImage(canvas, 0, (223 - j * 1.13) * d, W * d, d, Math.sin(j) * j * 0.13, 225 + j, W, 1.2);
  g.globalAlpha = 1;
  for (let j = 0; j < 900; j++) {
    let x = 340 + rnd() * 860,
      y = 225 + rnd() * 95;
    rect(
      x,
      y,
      3 + rnd() * 36,
      0.3 + rnd() * 0.8,
      Math.abs(x - 860) < rnd() * 70 ? color('#ffedb499', '#fbcb9188') : color('#d5ffff47', '#9edfea32'),
    );
  }
  // Small island with a lookout cabin.
  let front = color('#154d4d', '#0b2432'),
    closest = color('#103d3f', '#091c29');
  path(
    [
      [900, 248],
      [942, 238],
      [978, 225],
      [1035, 222],
      [1073, 210],
      [1200, 187],
      [1200, 254],
    ],
    front,
  );
  for (let i = 0; i < 68; i++) {
    let x = 950 + 250 * rnd();
    pine(x, 242 - (x - 950) * 0.17, rnd() * 60 + 10, front);
  }
  rect(973, 218, 44, 21, color('#963e2d', '#622f2c'));
  path(
    [
      [967, 218],
      [985, 201],
      [1008, 201],
      [1026, 218],
    ],
    color('#d86737', '#b54e32'),
  );
  path(
    [
      [969, 218],
      [985, 201],
      [999, 218],
      [999, 239],
      [969, 239],
    ],
    color('#853e2a', '#542d2c'),
  );
  path(
    [
      [965, 218],
      [985, 198],
      [1011, 198],
      [1029, 217],
      [1000, 217],
      [985, 204],
      [970, 219],
    ],
    color('#fa9150', '#e77c43'),
  );
  rect(1002, 194, 4, 10, closest);
  rect(981, 222, 7, 14, '#ffc370');
  rect(1003, 222, 9, 7, '#ffd888');
  rect(982, 211, 4, 4, '#ffd888');
  for (let i = 0; i < 8; i++) rect(927 + 10 * i, 240, 1.8, 10, closest);
  rect(925, 240, 88, 2, closest);
  for (let i = 0; i < 36; i++) {
    let x = 1015 + rnd() * 204;
    pine(x, 251 - rnd() * 14, 20 + (x - 1002) * 0.55 * rnd(), closest);
  }
  path(
    [
      [944, 252],
      [1046, 241],
      [1120, 230],
      [1200, 210],
      [1200, 320],
      [1133, 320],
      [1088, 277],
    ],
    closest,
  );
  for (let j = 0; j < 56; j++) {
    let x = 343 + rnd() * 273;
    pine(x, 320, 30 + (614 - x) * rnd() * 0.51, front);
  }
  path(
    [
      [250, 300],
      [492, 256],
      [636, 295],
      [718, 320],
      [225, 320],
    ],
    closest,
  );
  for (let [x, h] of [
    [1140, 165],
    [1171, 202],
    [1195, 232],
    [1093, 132],
    [566, 106],
    [629, 69],
  ])
    pine(x, 310, h, closest);
  for (let [x, y, w] of [
    [768, 67, 8],
    [794, 76, 6],
    [780, 86, 4],
    [747, 80, 4],
    [810, 60, 3],
  ]) {
    path(
      [
        [x - w, y - 3],
        [x - w * 0.35, y - 2],
        [x, y + 1],
        [x + w * 0.4, y - 3],
        [x + w, y - 5],
      ],
      color('#264e53', '#112a3d'),
      1.45,
    );
  }
  let f = night ? '#122b38' : '#e1f3ec',
    wash = g.createLinearGradient(210, 0, 704, 0);
  wash.addColorStop(0, f);
  wash.addColorStop(0.22, f + 'ed');
  wash.addColorStop(0.55, f + 'a2');
  wash.addColorStop(1, f + '00');
  rect(0, 0, 720, H, wash);
  let img = g.getImageData(0, 0, canvas.width, canvas.height);
  for (let j = 0; j < img.data.length; j += 4) {
    let t = (rnd() - 0.5) * 11;
    for (let k = 0; k < 3; k++) img.data[j + k] += t;
  }
  g.putImageData(img, 0, 0);
}
