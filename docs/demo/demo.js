/**
 * @fileoverview Draws the demo from a real run. Every frame depends only on
 * the time, so render.py can capture it exactly.
 */

const WIDTH = 1200;
const HEIGHT = 675;
const MARGIN = 48;
const RIGHT = 640;
const COLUMN = 344;
const NEWS_TOP = 190;
const INK = '#111';
const RED = '#e2001a';
const PAPER = '#fff';
const MUTED = '#6b6b6b';
const RULE = '#d4d4d4';
const SIZE = 9;
const NAMES = ['Sports fan', 'Entertainment fan', 'Current affairs fan'];
const PERSONAS = Object.keys(DATA.topics);
const TOPIC_NAMES = ['Sports', 'Entertainment', 'Current affairs'];

const SCENES = [
  {name: '', length: 3, draw: drawTitle},
  {name: 'News', length: 4.4, draw: drawNews},
  {name: 'Write', length: 7.4, draw: drawWrite},
  {name: 'Build', length: 8.6, draw: drawBuild},
  {name: 'Play', length: 10.4, draw: drawPlay},
  {name: 'Learn', length: 8, draw: drawLearn},
  {name: 'Test', length: 6.4, draw: drawTest},
];
const DURATION = SCENES.reduce((sum, scene) => sum + scene.length, 0);

const context = document.getElementById('stage').getContext('2d');

/** Returns eased progress from 0 to 1 between two times. */
function ease(time, start, length = 0.5) {
  const x = Math.min(1, Math.max(0, (time - start) / length));
  return 1 - Math.pow(1 - x, 3);
}

/** Draws one line of text and returns its width. */
function write(text, x, y, size, options = {}) {
  const {weight = 400, color = INK, align = 'left', alpha = 1} = options;
  context.save();
  context.globalAlpha *= alpha;
  context.font = `${weight} ${size}px "Helvetica Neue", Helvetica, Arial`;
  context.letterSpacing = `${size > 40 ? -size * 0.03 : 0}px`;
  context.textAlign = align;
  context.fillStyle = color;
  context.fillText(text, x, y);
  const width = context.measureText(text).width;
  context.restore();
  return width;
}

function measure(text, size, weight) {
  context.save();
  context.font = `${weight} ${size}px "Helvetica Neue", Helvetica, Arial`;
  context.letterSpacing = `${size > 40 ? -size * 0.03 : 0}px`;
  const {width} = context.measureText(text);
  context.restore();
  return width;
}

/** Breaks text into lines that fit the width. */
function wrap(text, size, weight, width) {
  const lines = [''];
  for (const word of text.split(' ')) {
    const longer = `${lines.at(-1)} ${word}`.trim();
    if (measure(longer, size, weight) > width && lines.at(-1)) {
      lines.push(word);
    } else {
      lines[lines.length - 1] = longer;
    }
  }
  return lines;
}

/** Draws wrapped text and returns the baseline after the last line. */
function paragraph(text, x, y, size, width, options = {}) {
  const lines = wrap(text, size, options.weight ?? 400, width);
  const leading = size * (size > 40 ? 1.04 : 1.3);
  lines.forEach((line, i) => write(line, x, y + i * leading, size, options));
  return y + lines.length * leading;
}

function heading(text, time, width = WIDTH - 2 * MARGIN, x = MARGIN) {
  paragraph(text, x, 92, 48, width, {weight: 700, alpha: ease(time, 0, 0.4)});
}

function box(x, y, width, height, color) {
  context.fillStyle = color;
  context.fillRect(x, y, width, height);
}

function outline(x, y, size, color, line = 1.5) {
  context.strokeStyle = color;
  context.lineWidth = line;
  const inset = line / 2;
  context.strokeRect(x + inset, y + inset, size - line, size - line);
}

/** Returns whether only the fan of a word's topic could know it. */
function isFanOnly(word) {
  return DATA.checks[word.id] < 0.5;
}

function cellsOf(word) {
  return [...word.answer].map((letter, i) => ({
    row: word.row - 1 + (word.direction === 'down' ? i : 0),
    col: word.col - 1 + (word.direction === 'across' ? i : 0),
    letter,
  }));
}

/** Returns the puzzle's cells, each with the words that pass through it. */
function puzzleCells() {
  const cells = new Map();
  for (const word of DATA.puzzle.words) {
    for (const {row, col, letter} of cellsOf(word)) {
      const key = `${row},${col}`;
      const cell = cells.get(key) ?? {row, col, letter, words: []};
      cell.words.push(word);
      cells.set(key, cell);
    }
  }
  return [...cells.values()];
}

const CELLS = puzzleCells();

/** Draws the puzzle with the given words filled in. */
function drawPuzzle(x, y, cell, filled) {
  for (const {row, col, letter, words} of CELLS) {
    const left = x + col * cell;
    const top = y + row * cell;
    const known = words.filter((word) => filled.has(word.id));
    const size = cell - 2;
    if (!known.length) {
      outline(left, top, size, '#a8a8a8', 1.25);
      continue;
    }
    box(left, top, size, size, known.every(isFanOnly) ? RED : INK);
    write(letter, left + size / 2, top + size * 0.72, cell * 0.6, {
      weight: 700, color: PAPER, align: 'center',
    });
  }
}

function drawTitle(time) {
  const close = ease(time, 2.35, 0.65);
  const width = WIDTH + (COLUMN - WIDTH) * close;
  const height = HEIGHT + (3 - HEIGHT) * close;
  box(MARGIN * close, NEWS_TOP * close, width, height, RED);
  const alpha = 1 - ease(time, 2.2, 0.3);
  const style = {weight: 700, color: PAPER, alpha};
  write('A crossword', MARGIN - 4, 150, 118, style);
  write('engine that', MARGIN - 4, 268, 118, style);
  write('learns.', MARGIN - 4, 386, 118, style);
  const note = {color: PAPER, alpha};
  write('News in. Puzzle out. Three players, one target:', MARGIN, 560, 30, note);
  write('everyone solves 5 or 6 of the 8 words.', MARGIN, 600, 30, note);
}

function shorten(text, size, width) {
  const fits = (line) => measure(line, size, 400) <= width;
  if (fits(text)) return text;
  let end = text.length;
  while (!fits(`${text.slice(0, end).trimEnd()}…`)) end--;
  return `${text.slice(0, end).trimEnd()}…`;
}

function drawNews(time) {
  const date = new Date(`${DATA.date}T12:00:00Z`).toLocaleDateString('en-GB', {
    day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC',
  });
  heading(`It reads one day's news. ${DATA.stories.length} stories.`, time);
  write(date, MARGIN, 136, 24, {color: MUTED, alpha: ease(time, 0.15)});
  Object.values(DATA.topics).forEach((topic, column) => {
    const x = MARGIN + column * 380;
    const start = 0.4 + column * 0.15;
    if (!column) box(x, NEWS_TOP, COLUMN, 3, RED);
    box(x, NEWS_TOP, COLUMN * ease(time, start, 0.6), 3, INK);
    write(TOPIC_NAMES[column], x, 226, 24, {
      weight: 700, alpha: ease(time, start),
    });
    DATA.stories.filter((story) => story.topic === topic)
        .forEach((story, i) => {
          write(shorten(story.title, 20, COLUMN), x, 270 + i * 42, 20, {
            alpha: ease(time, start + 0.3 + i * 0.1, 0.35),
          });
        });
  });
}

function drawClue(time, id, y, verdict) {
  const word = DATA.puzzle.words.find((item) => item.id === id);
  const color = isFanOnly(word) ? RED : INK;
  box(MARGIN, y, (WIDTH - 2 * MARGIN) * ease(time, 0, 0.6), 3, INK);
  const shown = word.clue.slice(0, Math.floor(time * 62));
  const end = paragraph(shown, MARGIN, y + 46, 28, 704, {});
  const top = Math.max(end, y + 86) - 12;
  [...word.answer].forEach((letter, i) => {
    const left = MARGIN + i * 50;
    if (time < 1.1) return;
    outline(left, top, 46, '#a8a8a8');
    if (time < 1.5 + i * 0.07) return;
    box(left, top, 46, 46, color);
    write(letter, left + 23, top + 34, 30, {
      weight: 700, color: PAPER, align: 'center',
    });
  });
  const alpha = ease(time, 2.2, 0.4);
  write('Tried from the headlines alone', 760, y + 46, 20, {
    color: MUTED, alpha,
  });
  write(verdict[0], 760, y + 88, 36, {weight: 700, color, alpha});
  write(verdict[1], 760, y + 122, 22, {alpha});
}

function drawWrite(time) {
  const [tested, kept] = DATA.clues;
  heading('It writes clues, then tries to solve them itself.', time);
  if (time > 0.4) {
    drawClue(time - 0.4, '3D', 150, ['Solved.', 'Anyone can get this one.']);
  }
  if (time > 3) {
    drawClue(time - 3, '1D', 350, ['Not solved.', 'It needs the sports story.']);
  }
  const alpha = ease(time, 5.4, 0.4);
  box(MARGIN, 550, (WIDTH - 2 * MARGIN) * ease(time, 5.4, 0.6), 3, INK);
  write(`${tested} clues tested. ${kept} kept.`, MARGIN, 594, 30, {
    weight: 700, alpha,
  });
}

function drawBuild(time) {
  const cell = 52;
  const top = 128;
  const searching = 3.6;
  const total = DATA.search.length;
  const progress = Math.min(1, Math.max(0, (time - 0.5) / (searching - 0.5)));
  const index = Math.min(total, 1 + Math.floor(progress * (total - 1)));
  const best = Math.max(
      ...DATA.search.slice(0, index).map((layout) => layout.chance));
  heading('It searches for the fairest mix.', time);
  if (time < searching + 0.1) {
    const shown = Math.floor((index - 1) / 8) * 8;
    DATA.search[shown].grid.forEach((line, row) => {
      [...line].forEach((letter, col) => {
        const left = MARGIN + col * cell;
        if (letter === '#') return;
        outline(left, top + row * cell, cell - 2, RULE);
        write(letter, left + 25, top + row * cell + 36, 29, {
          weight: 500, color: '#a8a8a8', align: 'center',
        });
      });
    });
  } else {
    const filled = new Set();
    const shared = DATA.puzzle.words.filter((word) => !isFanOnly(word));
    const fans = DATA.puzzle.words.filter(isFanOnly);
    shared.forEach((word, i) => {
      if (time > searching + 0.3 + i * 0.16) filled.add(word.id);
    });
    fans.forEach((word, i) => {
      if (time > searching + 2 + i * 0.3) filled.add(word.id);
    });
    drawPuzzle(MARGIN, top, cell, filled);
    const first = ease(time, searching + 0.3, 0.4);
    write(shared.length, RIGHT, 400, 96, {weight: 700, alpha: first});
    write('words the headlines give away', RIGHT + 76, 366, 26, {
      weight: 700, alpha: first,
    });
    write('within reach of everyone', RIGHT + 76, 398, 26, {alpha: first});
    const second = ease(time, searching + 2, 0.4);
    write(fans.length, RIGHT, 510, 96, {
      weight: 700, color: RED, alpha: second,
    });
    write('words that need the full story', RIGHT + 76, 476, 26, {
      weight: 700, color: RED, alpha: second,
    });
    write('one for each fan', RIGHT + 76, 508, 26, {alpha: second});
  }
  const alpha = ease(time, 0.3);
  write(index, RIGHT, 190, 64, {weight: 700, alpha});
  write('grids scored', RIGHT, 222, 22, {color: MUTED, alpha});
  write(`${Math.round(best * 100)}%`, RIGHT + 220, 190, 64, {
    weight: 700, alpha,
  });
  write('best odds that all three', RIGHT + 220, 222, 22, {
    color: MUTED, alpha,
  });
  write('land on 5 or 6', RIGHT + 220, 250, 22, {color: MUTED, alpha});
}

function drawPlay(time) {
  const cell = 34;
  const step = 0.85;
  const start = 0.9;
  heading('Three fixed players solve it. No answers shown.', time);
  PERSONAS.forEach((persona, column) => {
    const x = MARGIN + column * 399;
    const play = DATA.puzzle.plays.find((item) => item.persona === persona);
    const done = Math.floor((time - start) / step);
    const filled = new Set();
    play.attempts.slice(0, Math.max(0, done + 1)).forEach((attempt) => {
      const word = DATA.puzzle.words.find((item) => item.id === attempt.word);
      if (word.answer === attempt.guess) filled.add(word.id);
    });
    const own = DATA.topics[persona];
    const full = DATA.stories.filter((story) => story.topic === own).length;
    const alpha = ease(time, 0.15 + column * 0.1);
    write(NAMES[column], x, 142, 24, {weight: 700, alpha});
    write(`${full} stories read, ${DATA.stories.length - full} headlines seen`,
        x, 168, 19, {color: MUTED, alpha});
    drawPuzzle(x, 192, cell, filled);
    write(filled.size, x, 590, 92, {weight: 700, alpha});
    write('of 8', x + 60, 590, 24, {color: MUTED, alpha});
    if (done < 0) return;
    const finished = done >= play.attempts.length;
    const right = x + 304;
    if (finished) {
      write('On target', right, 590, 26, {weight: 700, align: 'right'});
      return;
    }
    const {word: id, guess} = play.attempts[done];
    const word = DATA.puzzle.words.find((item) => item.id === id);
    const correct = word.answer === guess;
    const color = !correct ? MUTED : isFanOnly(word) ? RED : INK;
    const width = write(guess || 'No idea', right, 590, 26, {
      weight: correct ? 700 : 400, color, align: 'right',
    });
    if (guess && !correct) box(right - width, 580, width, 2, MUTED);
  });
}

function drawLearn(time) {
  const rounds = DATA.rounds;
  const step = 0.95;
  const shown = Math.min(rounds.length, Math.floor((time - 0.9) / step) + 1);
  const [low, high] = DATA.target;
  const level = (score) => 560 - score * 46;
  heading('Then it studies the plays and updates itself.', time);
  const alpha = ease(time, 0.2);
  const plot = {left: MARGIN + 40, width: 480};
  context.save();
  context.globalAlpha = alpha;
  box(plot.left, level(high) - 23, plot.width, (high - low + 1) * 46, '#ececec');
  box(plot.left, level(0) + 23, plot.width, 3, INK);
  context.restore();
  for (const score of [0, 2, 4, 6, 8]) {
    write(score, MARGIN, level(score) + 7, 20, {color: MUTED, alpha});
  }
  write('Words solved by each player', MARGIN, 150, 22, {
    weight: 700, alpha,
  });
  write('Target', plot.left + 10, level(high) + 7, 20, {color: MUTED, alpha});
  rounds.forEach((round, i) => {
    const x = plot.left + 48 + i * 96;
    write(`Round ${i + 1}`, x, 614, 18, {
      align: 'center', color: i < shown ? INK : MUTED, alpha,
    });
    if (i >= shown) return;
    const grow = ease(time, 0.9 + i * step, 0.4);
    round.solved.forEach((score, j) => {
      const size = 24 * grow;
      const center = x + (j - 1) * 28;
      const hit = score >= low && score <= high;
      const left = center - size / 2;
      const top = level(score) - size / 2;
      if (hit) box(left, top, size, size, INK);
      else if (size > 4) outline(left, top, size, INK, 2.5);
    });
  });
  write('What it believes a player will solve', RIGHT, 150, 22, {
    weight: 700, alpha,
  });
  const labels = [
    'when the player read the story',
    'when the headlines give it away',
    'when neither is true',
  ];
  labels.forEach((label, i) => {
    const now = shown > 0 ? rounds[shown - 1].chances[i] : 0.5;
    const before = shown > 1 ? rounds[shown - 2].chances[i] : 0.5;
    const move = shown > 0 ? ease(time, 0.9 + (shown - 1) * step, 0.6) : 1;
    const value = before + (now - before) * move;
    const y = 250 + i * 130;
    write(`${Math.round(value * 100)}%`, RIGHT, y, 72, {weight: 700, alpha});
    write(label, RIGHT + 172, y - 4, 23, {alpha});
    context.save();
    context.globalAlpha = alpha;
    box(RIGHT, y + 20, 512, 8, '#ececec');
    box(RIGHT, y + 20, 512 * value, 8, i === 2 ? MUTED : INK);
    context.restore();
  });
}

function drawTest(time) {
  const [low, high] = DATA.target;
  const days = new Set(DATA.comparison.map((row) => row.news_date)).size;
  heading('Did it learn? Same news, same players.', time);
  write(`${days} unseen days, three plays each. A filled square is a player ` +
      'who solved 5 or 6.', MARGIN, 140, 24, {
    color: MUTED, alpha: ease(time, 0.2),
  });
  [['trained', 'After five rounds'], ['untrained', 'Before any rounds']]
      .forEach(([name, label], i) => {
        const y = 196 + i * 200;
        const start = 0.6 + i * 1.5;
        const scores = DATA.comparison
            .filter((row) => row.creator === name)
            .flatMap((row) => row.words_solved.flatMap(Object.values));
        const shown = Math.floor(ease(time, start, 1.5) * scores.length);
        const hits = scores.slice(0, shown)
            .filter((score) => score >= low && score <= high).length;
        const alpha = ease(time, start - 0.2);
        box(MARGIN, y, (WIDTH - 2 * MARGIN) * alpha, 3, INK);
        write(label, MARGIN, y + 42, 26, {weight: 700, alpha});
        const width = write(hits, MARGIN - 4, y + 156, 116, {
          weight: 700, alpha,
        });
        write(`of ${scores.length}`, MARGIN + width + 8, y + 156, 30, {
          color: MUTED, alpha,
        });
        const size = Math.min(70, 760 / Math.ceil(scores.length / 2));
        scores.slice(0, shown).forEach((score, j) => {
          const half = Math.ceil(scores.length / 2);
          const x = 400 + (j % half) * size;
          const top = y + 28 + Math.floor(j / half) * size;
          const hit = score >= low && score <= high;
          if (hit) box(x, top, size - 8, size - 8, INK);
          else outline(x, top, size - 8, '#a8a8a8', 2);
          write(score, x + (size - 8) / 2, top + size * 0.6, size * 0.4, {
            weight: 700, align: 'center', color: hit ? PAPER : MUTED,
          });
        });
      });
}

function drawSteps(current) {
  SCENES.slice(1).forEach((scene, i) => {
    const active = scene === current;
    write(scene.name, MARGIN + i * 92, 655, 18, {
      weight: active ? 700 : 400, color: active ? INK : MUTED,
    });
  });
}

/** Draws the frame at a time in seconds. */
function render(time) {
  box(0, 0, WIDTH, HEIGHT, PAPER);
  let start = 0;
  for (const scene of SCENES) {
    if (time < start + scene.length) {
      scene.draw(time - start);
      if (scene.name) drawSteps(scene);
      return;
    }
    start += scene.length;
  }
}

if (!location.hash) {
  const loop = (now) => {
    render((now / 1000) % DURATION);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
