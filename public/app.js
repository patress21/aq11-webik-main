let model = null;

// Načítanie natrénovaného modelu zo súboru aq11_model.json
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

// Diskretizácia podľa pravidiel z data_prep.py
function discretizePatient(sex, age, gammaGtp, hemoglobin, triglyceride, smk) {
  const sexClean = ['male', 'm', 'muz'].includes(sex.trim().toLowerCase()) ? 'Muz' : 'Zena';

  let ageCat = 'starsi';
  if (age < 35) ageCat = 'mlady';
  else if (age <= 54) ageCat = 'stredny';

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

// Kontrola, či pravidlo pokrýva profil pacienta
function covers(conditions, example) {
  for (const [attr, allowedVals] of Object.entries(conditions)) {
    if (!allowedVals.includes(example[attr])) {
      return false;
    }
  }
  return true;
}

// Klasifikácia príkladu a sčítanie pokrytia
function predictOne(example) {
  const matched = model.rules.filter(r => covers(r.conditions, example));

  if (matched.length === 0) {
    return { pred: model.default_class, matched: [] };
  }

  const scores = {};
  for (const r of matched) {
    scores[r.class] = (scores[r.class] || 0) + r.weight;
  }

  let bestClass = Object.keys(scores)[0];
  for (const cls in scores) {
    if (scores[cls] > scores[bestClass]) {
      bestClass = cls;
    }
  }

  return { pred: bestClass, matched: matched };
}

// Prevod pravidla do čitateľného tvaru
function formatRule(rule) {
  const parts = [];
  const sortedAttrs = Object.keys(rule.conditions).sort();

  for (const attr of sortedAttrs) {
    const vals = rule.conditions[attr].sort();
    if (vals.length === 1) {
      parts.push(`(${attr} = ${vals[0]})`);
    } else {
      parts.push(`(${attr} IN {${vals.join(', ')}})`);
    }
  }

  const cond = parts.length > 0 ? parts.join(' A ') : 'VŽDY';
  return `AK ${cond} POTOM ${model.target} = ${rule.class}  [pokrytie: ${rule.weight}]`;
}

// Formátovanie diskretizovaných hodnôt do prirodzeného jazyka
const labelsMap = {
  sex: { label: 'Pohlavie', values: { Muz: 'Muž', Zena: 'Žena' } },
  age: { label: 'Vek', values: { mlady: 'Mladý (< 35)', stredny: 'Stredný (35–54)', starsi: 'Starší (55+)' } },
  gamma_GTP: { label: 'γ-GTP', values: { normalna: 'Normálna', zvysena: 'Zvýšená', vysoka: 'Vysoká' } },
  hemoglobin: { label: 'Hemoglobín', values: { nizky: 'Nízky', normalny: 'Normálny', vysoky: 'Vysoký' } },
  triglyceride: { label: 'Triglyceridy', values: { normalne: 'Normálne', hranicne: 'Hraničné', vysoke: 'Vysoké' } },
  SMK_stat_type_cd: { label: 'Fajčenie', values: { nefajciar: 'Nefajčiar', byvaly_fajciar: 'Bývalý fajčiar', fajciar: 'Aktívny fajčiar' } }
};

function renderDiscretizedProfile(patient) {
  const grid = document.getElementById('discretized-grid');
  grid.innerHTML = '';

  for (const [key, value] of Object.entries(patient)) {
    const info = labelsMap[key] || { label: key, values: {} };
    const readableVal = info.values[value] || value;

    const chip = document.createElement('div');
    chip.className = 'chip-item';
    chip.innerHTML = `
      <span class="chip-title">${info.label}</span>
      <span class="chip-value">${readableVal}</span>
    `;
    grid.appendChild(chip);
  }
}

// Spracovanie odoslania formulára
document.getElementById('patient-form').addEventListener('submit', (e) => {
  e.preventDefault();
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
  const { pred, matched } = predictOne(patient);

  const resultCard = document.getElementById('result-card');
  const badge = document.getElementById('status-badge');
  const rulesList = document.getElementById('rules-list');
  const rulesCount = document.getElementById('rules-count');

  resultCard.classList.remove('hidden');

  // Vykreslenie človekom čitateľných hodnôt namiesto JSON bloku
  renderDiscretizedProfile(patient);

  const isDrinker = pred === 'Y';
  badge.textContent = isDrinker ? 'PIJE ALKOHOL (Trieda: Y)' : 'NEPIJE ALKOHOL (Trieda: N)';
  badge.className = `badge ${isDrinker ? 'badge-danger' : 'badge-success'}`;

  rulesCount.textContent = matched.length;
  rulesList.innerHTML = '';

  if (matched.length > 0) {
    matched.slice(0, 10).forEach(r => {
      const li = document.createElement('li');
      li.textContent = formatRule(r);
      rulesList.appendChild(li);
    });
  } else {
    const li = document.createElement('li');
    li.textContent = 'Žiadne pravidlo presne nepokrylo zadaný profil -> použitá predvolená trieda (default class).';
    rulesList.appendChild(li);
  }

  resultCard.scrollIntoView({ behavior: 'smooth' });
});

loadModel();