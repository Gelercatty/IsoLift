(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const params = new URLSearchParams(location.search);
  const local = location.protocol === 'file:';
  const origin = local ? 'null' : location.origin;
  const frame = byId('islands'), cover = byId('cover'), tour = byId('tour');
  const replay = byId('replay');
  const copy = new Map(Array.from(document.querySelectorAll('[data-en]'), node => [node, node.textContent]));
  const tourLabel = tour.querySelector('span');
  let lang = params.get('lang') === 'en' ? 'en' : 'zh';
  let ready = false, touring = false, paused = null, loadTimeout;
  let autoStart = location.hash === '#tour' || params.get('tour') === '1';

  function send(name, extras = {}) {
    if (ready) frame.contentWindow.postMessage({type: 'paper:' + name, ...extras}, local ? '*' : origin);
  }

  function setTour(value) {
    touring = value;
    tourLabel.textContent = touring
      ? (lang === 'en' ? 'Play' : '自己玩')
      : (lang === 'en' ? tourLabel.dataset.en : copy.get(tourLabel));
  }

  function translate(next, fromGame = false) {
    lang = next;
    const en = lang === 'en';
    document.documentElement.lang = en ? 'en' : 'zh-CN';
    for (const [node, zh] of copy) node.textContent = en ? node.dataset.en : zh;
    for (const id of ['zh', 'en']) byId(id).setAttribute('aria-pressed', String(lang === id));
    frame.title = en ? 'Lamplighter' : '双岛点灯人';
    document.title = 'IsoLift — ' + frame.title;
    byId('game').setAttribute('aria-label', frame.title);
    setTour(touring);
    if (!fromGame) send('language', {lang});
  }

  function changeLanguage(next, fromGame = false) {
    if (lang === next) return;
    translate(next, fromGame);
    // Some browsers allow only fragment edits for local files.
    if (!local) {
      const url = new URL(location.href);
      url.searchParams.set('lang', lang);
      history.replaceState(history.state, '', url);
    }
  }
  for (const id of ['zh', 'en']) byId(id).onclick = () => changeLanguage(id);

  function updateViewport() {
    if (ready && document.hidden !== paused) {
      paused = document.hidden;
      send('pause', {paused});
    }
  }
  document.addEventListener('visibilitychange', updateViewport);

  function launch(watch, automatic = false) {
    if (!ready) return;
    if (!automatic) {
      if (location.hash !== '#game') history.pushState(history.state, '', '#game');
      window.scrollTo({top:0,behavior:'instant'});
      updateViewport();
    }
    setTour(watch);
    send(watch ? 'tour' : 'replay');
    paused = false;
    if (!automatic) frame.focus({preventScroll:true});
  }
  tour.onclick = () => launch(!touring);
  replay.onclick = () => launch(false);

  function loading(state) {
    clearTimeout(loadTimeout);
    ready = state === 'ready';
    replay.disabled = tour.disabled = !ready;
    byId('scene').setAttribute('aria-busy', String(state === 'loading'));
    byId('loading').hidden = state !== 'loading';
    byId('fallback').hidden = state !== 'error';
    cover.classList.toggle('ready', ready);
    frame.inert = !ready;
    frame.tabIndex = ready ? 0 : -1;
  }

  function loadGame() {
    loading('loading');
    paused = null;
    setTour(false);
    const url = new URL('./game.html?v=4f6bf74ce087', location.href);
    url.searchParams.set('paper', '1');
    url.searchParams.set('lang', lang);
    if (params.get('town') === '2') url.searchParams.set('town', '2');
    frame.src = url.href;
    // An iframe may also fire "load" when its URL returned an error document.
    // A late ready message still replaces the fallback on slow connections.
    loadTimeout = setTimeout(() => loading('error'), 60000);
  }
  byId('retry').onclick = loadGame;
  frame.addEventListener('error', () => loading('error'));

  addEventListener('message', event => {
    const data = event.data;
    if (event.source !== frame.contentWindow || event.origin !== origin || !data || typeof data !== 'object') return;
    if (data.type === 'lamplighter:error') {
      loading('error');
      return;
    }
    if (data.type === 'lamplighter:ready' && !ready) {
      loading('ready');
      send('language', {lang});
      updateViewport();
      if (autoStart && !paused) launch(true, true);
      autoStart = false;
      return;
    }
    if (!ready) return;
    switch (data.type) {
      case 'lamplighter:language':
        if (data.lang === 'en' || data.lang === 'zh') changeLanguage(data.lang, true);
        break;
      case 'lamplighter:progress':
      case 'lamplighter:interaction':
        if (data.tour === false) setTour(false);
        break;
      case 'lamplighter:complete':
        setTour(false);
        break;
    }
  });

  translate(lang);
  loadGame();
})();
