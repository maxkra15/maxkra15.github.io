(() => {
  'use strict';

  const demo = document.querySelector('[data-reset-bank]');
  if (!demo) return;
  const find = name => demo.querySelector(`[data-bank-${name}]`);
  const slots = [
    { joint: '0.10', goal: '0.30' },
    { joint: '0.55', goal: '0.45' },
    { joint: '0.80', goal: '0.55' },
  ];
  const defaultStart = { joint: '0.25', goal: '0.35' };
  const outcome = find('outcome');
  const choice = find('choice');
  const advance = find('advance');
  const status = find('status');
  let startedFrom;
  let nextSlot;
  let phase;
  let counts;

  const slotName = slot => slot < 0 ? 'a default start' : `slot ${slot}`;

  function draw() {
    find('from').textContent = slotName(startedFrom);
    find('rows').replaceChildren(...slots.map(({ joint, goal }, slot) => {
      const row = document.createElement('tr');
      row.dataset.previous = String(slot === startedFrom);
      row.dataset.next = String(slot === nextSlot);
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = slot;
      row.append(label);
      for (const value of [joint, goal, `${counts[slot].successes} / ${counts[slot].ended}`]) {
        const cell = row.insertCell();
        cell.textContent = value;
      }
      return row;
    }));
    outcome.disabled = choice.disabled = phase !== 'end';
    advance.textContent = {
      end: 'Credit and choose next start',
      pick: 'Restore World B',
      restore: 'End another episode',
    }[phase];
  }

  function showB(state) {
    find('joint').textContent = `${state.joint} rad`;
    find('goal').textContent = `${state.goal} m`;
  }

  function creditAndPick() {
    const succeeded = outcome.value === 'success';
    let credit = 'The episode started from the default state, so no slot gets credit.';
    if (startedFrom >= 0) {
      counts[startedFrom].ended++;
      counts[startedFrom].successes += Number(succeeded);
      credit = `Counted ${succeeded ? 'a success' : 'an unsuccessful episode'} for ${slotName(startedFrom)}.`;
    }
    nextSlot = {
      draw: () => Math.floor(Math.random() * slots.length),
      default: () => -1,
    }[choice.value]?.() ?? Number(choice.value);
    phase = 'pick';
    status.textContent = `${credit} World B will start from ${slotName(nextSlot)}.`;
  }

  function restore() {
    const snapshot = nextSlot < 0 ? defaultStart : slots[nextSlot];
    showB(snapshot);
    startedFrom = nextSlot;
    nextSlot = null;
    phase = 'restore';
    status.textContent = startedFrom < 0
      ? 'Kept World B’s default reset values. World A kept running.'
      : `Restored World B’s joint from ${slotName(startedFrom)} and installed its stored goal after commands resampled. World A kept running.`;
  }

  function restart() {
    startedFrom = 1;
    nextSlot = null;
    phase = 'end';
    counts = slots.map(() => ({ successes: 0, ended: 0 }));
    outcome.value = 'success';
    choice.value = '2';
    showB({ joint: '0.98', goal: slots[startedFrom].goal });
    status.textContent = 'Reset mask [0, 1]. World B’s episode started from slot 1.';
    draw();
  }

  advance.addEventListener('click', () => {
    if (phase === 'end') creditAndPick();
    else if (phase === 'pick') restore();
    else {
      phase = 'end';
      showB({ joint: '0.98', goal: (slots[startedFrom] ?? defaultStart).goal });
      status.textContent = `Reset mask [0, 1]. World B’s episode started from ${slotName(startedFrom)}.`;
    }
    draw();
  });
  find('restart').addEventListener('click', restart);
  restart();
  demo.hidden = false;
})();
