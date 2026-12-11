(() => {
  const lab = document.querySelector('#mdp2-lab');
  if (!lab) return;

  const episodeLimit = 4;
  const initialWorlds = [
    {name: 'A', position: -0.34, angle: -14, age: 0, push: 35},
    {name: 'B', position: 0.84, angle: 16, age: 1, push: 65},
    {name: 'C', position: 0.09, angle: -8, age: 3, push: -25},
  ];
  const labels = {
    ready: 'Step physics',
    physics: 'Evaluate outcomes',
    evaluate: 'Apply masked reset',
    reset: 'Read observations',
    observe: 'Step physics',
  };
  const outcomes = {
    continuing: 'Continues',
    terminated: 'Terminated · travel limit',
    truncated: 'Truncated · time limit',
  };
  const phases = [...lab.querySelectorAll('[data-mdp2-phase]')];
  const template = lab.querySelector('[data-mdp2-world-template]');
  const container = lab.querySelector('[data-mdp2-worlds]');
  const mask = lab.querySelector('[data-mdp2-mask]');
  const status = lab.querySelector('[data-mdp2-status]');
  const advance = lab.querySelector('[data-mdp2-advance]');
  const includeFinal = lab.querySelector('[data-mdp2-include-final]');

  const worlds = initialWorlds.map(initial => {
    const element = template.content.firstElementChild.cloneNode(true);
    const input = element.querySelector('input');
    element.querySelector('[data-mdp2-name]').textContent = 'World ' + initial.name;
    input.setAttribute('aria-label', 'Push in world ' + initial.name);
    container.append(element);
    return {
      initial,
      element,
      input,
      cart: element.querySelector('.mdp2-cart'),
      pole: element.querySelector('.mdp2-pole'),
      age: element.querySelector('[data-mdp2-age]'),
      push: element.querySelector('[data-mdp2-push]'),
      outcome: element.querySelector('[data-mdp2-outcome]'),
      readings: element.querySelector('.mdp2-world-results'),
      reward: element.querySelector('[data-mdp2-reward]'),
      final: element.querySelector('[data-mdp2-final]'),
      next: element.querySelector('[data-mdp2-next]'),
    };
  });

  let phase;
  let results;
  let state;

  function updatePush(world) {
    const push = Number(world.input.value);
    world.push.textContent = (push > 0 ? '+' : '') + push + '%';
    const spoken = push ? Math.abs(push) + '% ' + (push < 0 ? 'left' : 'right') : 'No push';
    world.input.setAttribute('aria-valuetext', spoken);
  }

  function setReading(row, value) {
    row.hidden = value === undefined;
    row.querySelector('dd').textContent = value ?? '';
  }

  function observation({position, angle}) {
    return position.toFixed(2) + ' position · ' + angle.toFixed(1) + '° pole';
  }

  function render(message) {
    const currentPhase = phases.findIndex(element => element.dataset.mdp2Phase === phase);
    phases.forEach((element, index) => {
      element.toggleAttribute('data-complete', index < currentPhase);
      if (index === currentPhase) element.setAttribute('aria-current', 'step');
      else element.removeAttribute('aria-current');
    });

    const acceptingInputs = phase === 'ready' || phase === 'observe';
    includeFinal.disabled = !acceptingInputs;
    worlds.forEach((world, index) => {
      const {position, angle, age} = state[index];
      world.cart.style.setProperty('--cart-position', (position * 33) + '%');
      world.pole.style.setProperty('--pole-angle', angle + 'deg');
      world.age.textContent = age + ' / ' + episodeLimit + ' steps';
      world.input.disabled = !acceptingInputs;

      const result = results?.[index];
      const outcome = result?.outcome;
      world.element.dataset.outcome = outcome || 'pending';
      const pending = phase === 'physics' ? 'Awaiting check' : 'Active';
      world.outcome.textContent = outcomes[outcome] || pending;
      world.readings.hidden = !result;
      setReading(world.reward, result?.reward.toFixed(2));
      setReading(world.final, result?.finalObservation);
      const canObserve = result && (!result.shouldReset || phase === 'observe');
      setReading(world.next, canObserve ? observation(state[index]) : undefined);
    });

    mask.textContent = results ? '[' + results.map(result => Number(result.shouldReset)).join(', ') + ']' : '—';
    advance.textContent = labels[phase];
    status.textContent = message;
  }

  function evaluateOutcome(world) {
    let outcome = 'continuing';
    if (Math.abs(world.position) > 1) outcome = 'terminated';
    else if (world.age >= episodeLimit) outcome = 'truncated';

    // An illustrative score uses the alive or failure term and squared pole angle.
    const reward = (outcome === 'terminated' ? -2 : 1) - (world.angle * Math.PI / 180) ** 2;
    const shouldReset = outcome !== 'continuing';
    return {
      outcome,
      reward,
      shouldReset,
      finalObservation: shouldReset && includeFinal.checked ? observation(world) : undefined,
    };
  }

  function describeResetWorlds() {
    const names = worlds.filter((_, index) => results[index].shouldReset).map(world => world.initial.name);
    return names.length ? (names.length === 1 ? 'world ' : 'worlds ') + names.join(', ') : '';
  }

  function restart() {
    lab.classList.remove('mdp2-moving');
    state = initialWorlds.map(({position, angle, age}) => ({position, angle, age}));
    phase = 'ready';
    results = null;
    includeFinal.checked = includeFinal.defaultChecked;
    worlds.forEach(world => {
      world.input.value = world.initial.push;
      updatePush(world);
    });
    render('Adjust a push and step the physics.');
  }

  advance.addEventListener('click', event => {
    if (phase === 'physics') {
      results = state.map(evaluateOutcome);
      phase = 'evaluate';
      const descriptions = results.map(({outcome}, index) => {
        const name = 'World ' + worlds[index].initial.name;
        if (outcome === 'terminated') return name + ' terminated at the travel limit';
        if (outcome === 'truncated') return name + ' truncated at the time limit';
        return name + ' continues';
      });
      const bits = results.map(result => Number(result.shouldReset));
      render(descriptions.join('. ') + '. Reset mask [' + bits.join(', ') + '].');
    } else if (phase === 'evaluate') {
      lab.classList.remove('mdp2-moving');
      state = state.map((world, index) => results[index].shouldReset ? {position: 0, angle: 0, age: 0} : world);
      phase = 'reset';
      const resetWorlds = describeResetWorlds();
      render(resetWorlds
        ? 'Reset applied to ' + resetWorlds + '. Their rewards and outcomes still describe the step that ended.'
        : 'All worlds keep their current state. The reset mask is all zeros.');
    } else if (phase === 'reset') {
      phase = 'observe';
      const resetWorlds = describeResetWorlds();
      render(resetWorlds
        ? 'The next policy input for ' + resetWorlds + ' comes from the new episodes. Continuing worlds keep their readings from Evaluate.'
        : 'All returned observations come from the worlds that just stepped.');
    } else {
      // Schematic motion keeps the focus on what the environment does after physics.
      lab.classList.toggle('mdp2-moving', event.detail > 0);
      state = state.map((world, index) => {
        const push = Number(worlds[index].input.value) / 100;
        return {
          position: world.position + 0.4 * push,
          angle: Math.max(-40, Math.min(40, world.angle - 16 * push)),
          age: world.age + 1,
        };
      });
      results = null;
      phase = 'physics';
      render('The carts moved. Evaluate the travel limits and episode timers.');
    }
  });
  lab.querySelector('[data-mdp2-restart]').addEventListener('click', restart);
  worlds.forEach(world => world.input.addEventListener('input', () => updatePush(world)));
  restart();
  lab.parentElement.querySelector('[data-mdp2-fallback]').hidden = true;
  lab.hidden = false;
})();
