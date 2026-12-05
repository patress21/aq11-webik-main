let model = null;
let lastEvaluation = null;

// Ukážkové profily na rýchle testovanie
const PRESETS = {
  healthy: {
    sex: 'Zena',
    age: 31,
    gamma_gtp: 18,
    hemoglobin: 13.8,
    triglyceride: 95,
    smk: 1
  },
  borderline: {
    sex: 'Muz',
    age: 42,
    gamma_gtp: 45,
    hemoglobin: 14.5,
    triglyceride: 165,
    smk: 2
  },
  risk: {
    sex: 'Muz',
    age: 48,
    gamma_gtp: 92,
    hemoglobin: 16.1,
    triglyceride: 245,
    smk: 3
  }
};

// Mapovanie interných hodnôt na čitateľné slovenské popisky a klinickú úroveň
const LABELS_MAP = {
  sex: {
    title: 'POHLAVIE',
    readableAttr: 'Pohlavie',
    values: {
      Muz: { text: 'Muž', level: 'neutral' },
      Zena: { text: 'Žena', level: 'neutral' }
    }
  },
  age: {
    title: 'VEK',
    readableAttr: 'Vek',
    values: {
      mlady: { text: 'Mladý (< 35)', short: 'mladý', level: 'neutral' },
      stredny: { text: 'Stredný (35–54)', short: 'stredný', level: 'neutral' },
      starsi: { text: 'Starší (55+)', short: 'starší', level: 'neutral' }
    }
  },
  gamma_GTP: {
    title: 'γ-GTP',
    readableAttr: 'γ-GTP',
    values: {
      normalna: { text: 'Normálna', short: 'normálna', level: 'ok' },
      zvysena: { text: 'Zvýšená', short: 'zvýšená', level: 'warn' },
      vysoka: { text: 'Vysoká', short: 'vysoká', level: 'danger' }
    }
  },
  hemoglobin: {
    title: 'HEMOGLOBÍN',
    readableAttr: 'Hemoglobín',
    values: {
      nizky: { text: 'Nízky', short: 'nízky', level: 'danger' },
      normalny: { text: 'Normálny', short: 'normálny', level: 'ok' },
      vysoky: { text: 'Vysoký', short: 'vysoký', level: 'danger' }
    }
  },
  triglyceride: {
    title: 'TRIGLYCERIDY',
    readableAttr: 'Triglyceridy',
    values: {
      normalne: { text: 'Normálne', short: 'normálne', level: 'ok' },
      hranicne: { text: 'Hraničné', short: 'hraničné', level: 'warn' },
      vysoke: { text: 'Vysoké', short: 'vysoké', level: 'danger' }
    }
  },
  SMK_stat_type_cd: {
    title: 'FAJČENIE',
    readableAttr: 'Fajčenie',
    values: {
      nefajciar: { text: 'Nefajčiar', short: 'nefajčiar', level: 'ok' },
      byvaly_fajciar: { text: 'Bývalý fajčiar', short: 'bývalý fajčiar', level: 'warn' },
      fajciar: { text: 'Aktívny fajčiar', short: 'aktívny fajčiar', level: 'danger' }
    }
  }
};

// Načítanie modelu zo súboru aq11_model.json
async function loadModel() {
  try {
    const response = await fetch('aq11_model.json');
    if (!response.ok) {
      throw new Error('Nepodarilo sa načítať aq11_model.json');
    }
    model = await response.json();
    console.log(`[INFO] Model načítaný: ${model.rules.length} pravidiel.`);
  } catch (err) {
    alert('Chyba pri načítaní súboru aq11_model.json. Skontroluj, či je v rovnakom priečinku.');
    console.error(err);
  }
}

// Diskretizácia v 100 % zhode s data_prep.py
function discretizePatient(sex, age, gammaGtp, hemoglobin, triglyceride, smk) {
  const sexClean = ['male', 'm', 'muz'].includes(sex.trim().toLowerCase()) ? 'Muz' : 'Zena';

  let ageCat = 'starsi';
  if (age < 35) ageCat = 'mlady';
  else if (age < 55) ageCat = 'stredny';

  let gtpCat = 'vysoka';
  if (gammaGtp <= 30) gtpCat = 'normalna';
  else if (gammaGtp <= 60) gtpCat = 'zvysena';

  let hbCat = 'vysoky';
  if (hemoglobin < 13.0) hbCat = 'nizky';
  else if (hemoglobin <= 15.5) hbCat = 'normalny';

  let tgCat = 'vysoke';
  if (triglyceride < 150) tgCat = 'normalne';
  else if (triglyceride <= 200) tgCat = 'hranicne';

  const smkMap = { 1: 'nefajciar', 2: 'byvaly_fajciar', 3: 'fajciar' };
  const smkCat = smkMap[smk] || 'nefajciar';

  return {
    sex: sexClean,
    age: ageCat,
    gamma_GTP: gtpCat,
    hemoglobin: hbCat,
    triglyceride: tgCat,
    SMK_stat_type_cd: smkCat
  };
}

// Overenie pokrytia pravidla
function covers(conditions, example) {
  for (const [attr, allowedVals] of Object.entries(conditions)) {
    if (!allowedVals.includes(example[attr])) {
      return false;
    }
  }
  return true;
}

// Klasifikácia jedného pacienta a výpočet váhového skóre pre Y a N
function predictOne(example) {
  const matched = model.rules.filter((r) => covers(r.conditions, example));

  if (matched.length === 0) {
    return {
      pred: model.default_class,
      matched: [],
      scoreY: 0,
      scoreN: 0
    };
  }

  const scores = {};
  for (const r of matched) {
    scores[r.class] = (scores[r.class] || 0) + r.weight;
  }

  let bestClass = Object.keys(scores)[0];
  for (const cls of Object.keys(scores)) {
    if (scores[cls] > scores[bestClass]) {
      bestClass = cls;
    }
  }

  return {
    pred: bestClass,
    matched,
    scoreY: scores.Y || 0,
    scoreN: scores.N || 0
  };
}

// Vykreslenie profilu so semaforovým zvýraznením
function renderDiscretizedProfile(patient) {
  const grid = document.getElementById('discretized-grid');
  grid.innerHTML = '';

  for (const [key, value] of Object.entries(patient)) {
    const attrInfo = LABELS_MAP[key];
    const title = attrInfo ? attrInfo.title : key;
    const valInfo = attrInfo && attrInfo.values[value] ? attrInfo.values[value] : { text: value, level: 'neutral' };

    const chip = document.createElement('div');
    chip.className = `chip-item chip-${valInfo.level}`;
    chip.innerHTML = `
      <span class="chip-title">${title}</span>
      <span class="chip-value">${valInfo.text}</span>
    `;
    grid.appendChild(chip);
  }
}

// Formátovanie pravidla do ľudsky čitateľnej alebo technickej podoby
function buildRuleHtml(rule, techMode) {
  const sortedAttrs = Object.keys(rule.conditions).sort();

  if (techMode) {
    const parts = sortedAttrs.map((attr) => {
      const vals = [...rule.conditions[attr]].sort();
      return vals.length === 1 ? `(${attr} = ${vals[0]})` : `(${attr} IN {${vals.join(', ')}})`;
    });
    const cond = parts.length > 0 ? parts.join(' <span class="rule-kw">A</span> ') : 'VŽDY';
    return `<span class="rule-kw">AK</span> ${cond} <span class="rule-kw">POTOM</span> ${model.target} = ${rule.class}`;
  }

  const parts = sortedAttrs.map((attr) => {
    const attrInfo = LABELS_MAP[attr];
    const attrName = attrInfo ? attrInfo.readableAttr : attr;
    const vals = [...rule.conditions[attr]].sort().map((v) => {
      if (attrInfo && attrInfo.values[v]) {
        return attrInfo.values[v].short || attrInfo.values[v].text;
      }
      return v;
    });

    if (vals.length === 1) {
      return `${attrName} je <strong>${vals[0]}</strong>`;
    }
    return `${attrName} je <strong>${vals.join(' alebo ')}</strong>`;
  });

  const cond = parts.length > 0 ? parts.join(' <span class="rule-kw">A</span> ') : 'vždy';
  const verdict = rule.class === 'Y' ? 'pije alkohol' : 'nepije alkohol';
  return `<span class="rule-kw">AK</span> ${cond} <span class="rule-kw">POTOM</span> pacient <strong>${verdict}</strong>`;
}

// Vykreslenie zoznamu uplatnených pravidiel
function renderRules() {
  if (!lastEvaluation) return;

  const { matched } = lastEvaluation;
  const techMode = document.getElementById('tech-toggle').checked;
  const rulesList = document.getElementById('rules-list');
  const rulesCount = document.getElementById('rules-count');

  rulesCount.textContent = matched.length;
  rulesList.innerHTML = '';

  if (matched.length === 0) {
    const li = document.createElement('li');
    li.className = 'rule-empty';
    li.textContent = 'Žiadne pravidlo presne nepokrylo zadaný profil – systém použil predvolenú triedu modelu.';
    rulesList.appendChild(li);
    return;
  }

  matched.slice(0, 10).forEach((rule) => {
    const li = document.createElement('li');
    const isY = rule.class === 'Y';
    li.className = `rule-item ${isY ? 'rule-y' : 'rule-n'}`;

    li.innerHTML = `
      <span class="rule-text ${techMode ? 'tech-mode' : ''}">${buildRuleHtml(rule, techMode)}</span>
      <span class="rule-meta">
        <span class="rule-class-tag ${isY ? 'rule-class-y' : 'rule-class-n'}">Trieda ${rule.class}</span>
        <span class="rule-weight">Pokrytie: ${rule.weight}</span>
      </span>
    `;
    rulesList.appendChild(li);
  });
}

// Vykreslenie váhového skóre
function renderScoreBox(scoreY, scoreN, matchedCount) {
  const scoreValues = document.getElementById('score-values');
  const barY = document.getElementById('score-bar-y');
  const barN = document.getElementById('score-bar-n');
  const scoreNote = document.getElementById('score-note');

  const total = scoreY + scoreN;
  scoreValues.textContent = `Y: ${scoreY} vs. N: ${scoreN}`;

  if (matchedCount === 0 || total === 0) {
    barY.style.width = '0%';
    barN.style.width = '0%';
    scoreNote.textContent = 'Bez zhody pravidiel – použitá predvolená trieda.';
    return;
  }

  const pctY = Math.round((scoreY / total) * 100);
  const pctN = 100 - pctY;
  barY.style.width = `${pctY}%`;
  barN.style.width = `${pctN}%`;
  scoreNote.textContent = `Podiel váh: ${pctY} % pre Y (pije) · ${pctN} % pre N (nepije)`;
}

// Vyhodnotenie formulára
function evaluateForm(shouldScroll = true) {
  if (!model) {
    alert('Model ešte nie je načítaný.');
    return;
  }

  const sex = document.getElementById('sex').value;
  const age = parseFloat(document.getElementById('age').value);
  const gammaGtp = parseFloat(document.getElementById('gamma_gtp').value);
  const hemoglobin = parseFloat(document.getElementById('hemoglobin').value);
  const triglyceride = parseFloat(document.getElementById('triglyceride').value);
  const smk = parseInt(document.getElementById('smk').value, 10);

  const patient = discretizePatient(sex, age, gammaGtp, hemoglobin, triglyceride, smk);
  const result = predictOne(patient);
  lastEvaluation = { patient, ...result };

  const resultCard = document.getElementById('result-card');
  const badge = document.getElementById('status-badge');
  const isDrinker = result.pred === 'Y';

  resultCard.classList.remove('hidden', 'result-danger', 'result-success');
  resultCard.classList.add(isDrinker ? 'result-danger' : 'result-success');

  badge.textContent = isDrinker ? 'PIJE ALKOHOL (Trieda: Y)' : 'NEPIJE ALKOHOL (Trieda: N)';
  badge.className = `badge ${isDrinker ? 'badge-danger' : 'badge-success'}`;

  renderScoreBox(result.scoreY, result.scoreN, result.matched.length);
  renderDiscretizedProfile(patient);
  renderRules();

  if (shouldScroll) {
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

// Odoslanie formulára
document.getElementById('patient-form').addEventListener('submit', (e) => {
  e.preventDefault();
  evaluateForm(true);
});

// Prepínač zobrazenia technického zápisu pravidiel
document.getElementById('tech-toggle').addEventListener('change', () => {
  renderRules();
});

// Tlačidlá rýchlych predvolieb
document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;

    document.getElementById('sex').value = preset.sex;
    document.getElementById('age').value = preset.age;
    document.getElementById('gamma_gtp').value = preset.gamma_gtp;
    document.getElementById('hemoglobin').value = preset.hemoglobin;
    document.getElementById('triglyceride').value = preset.triglyceride;
    document.getElementById('smk').value = preset.smk;

    if (model) {
      evaluateForm(true);
    }
  });
});

loadModel();