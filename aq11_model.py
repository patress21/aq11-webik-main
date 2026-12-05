import json


class AQ11:
    def __init__(self, features, target, maxstar=5):
        self.features = features
        self.target = target
        self.maxstar = maxstar
        self.domains = {}
        self.rules = []
        self.default_class = None

    @staticmethod
    def covers(complex_rule, example):
        """Vráti True, ak komplex (pravidlo) pokrýva daný príklad."""
        for attr, allowed_vals in complex_rule.items():
            if example[attr] not in allowed_vals:
                return False
        return True

    @staticmethod
    def is_more_general_or_equal(c1, c2):
        """Vráti True, ak je komplex c1 všeobecnejší alebo rovný komplexu c2."""
        for attr, vals1 in c1.items():
            if attr not in c2:
                return False
            if not c2[attr].issubset(vals1):
                return False
        return True

    def _lef_score(self, complex_rule, uncovered_pos):
        """LEF kritérium pre výber najlepšieho komplexu."""
        cov_count = sum(1 for ex in uncovered_pos if self.covers(complex_rule, ex))
        num_selectors = len(complex_rule)
        generality = sum(len(vals) for vals in complex_rule.values())
        return (cov_count, -num_selectors, generality)

    def _absorb(self, star):
        """Odstráni redundantné komplexy z hviezdy."""
        filtered = []
        for i, c1 in enumerate(star):
            subsumed = False
            for j, c2 in enumerate(star):
                if i != j and self.is_more_general_or_equal(c2, c1):
                    if self.is_more_general_or_equal(c1, c2) and j > i:
                        continue
                    subsumed = True
                    break
            if not subsumed:
                filtered.append(c1)
        return filtered

    def _generate_star(self, seed, neg_examples, uncovered_pos):
        """Procedúra STAR: nájde najlepší komplex pokrývajúci seed a 0 negatívnych príkladov."""
        star = [{}]

        for neg in neg_examples:
            new_star = []
            changed = False

            for comp in star:
                if not self.covers(comp, neg):
                    new_star.append(comp)
                else:
                    changed = True
                    for attr in self.features:
                        if seed[attr] != neg[attr]:
                            new_comp = {k: set(v) for k, v in comp.items()}
                            if attr not in new_comp:
                                new_comp[attr] = set(self.domains[attr]) - {neg[attr]}
                            else:
                                new_comp[attr] = new_comp[attr] - {neg[attr]}
                            if new_comp[attr]:
                                new_star.append(new_comp)

            if changed:
                new_star = self._absorb(new_star)
                if len(new_star) > self.maxstar:
                    new_star.sort(key=lambda c: self._lef_score(c, uncovered_pos), reverse=True)
                    new_star = new_star[:self.maxstar]
                star = new_star

        star.sort(key=lambda c: self._lef_score(c, uncovered_pos), reverse=True)
        return star[0]

    def fit(self, train_df):
        """Vygeneruje bázu znalostí (pravidlá) pre všetky triedy v trénovacej množine."""
        records = train_df.to_dict(orient='records')
        self.domains = {f: set(train_df[f].unique()) for f in self.features}
        self.default_class = train_df[self.target].value_counts().index[0]
        self.rules = []

        classes = sorted(train_df[self.target].unique())
        for cls in classes:
            pos_all = [r for r in records if r[self.target] == cls]
            neg_all = [r for r in records if r[self.target] != cls]
            uncovered_pos = list(pos_all)

            while uncovered_pos:
                seed = uncovered_pos[0]
                best_complex = self._generate_star(seed, neg_all, uncovered_pos)
                total_cov = sum(1 for ex in pos_all if self.covers(best_complex, ex))

                self.rules.append({
                    'class': cls,
                    'complex': best_complex,
                    'coverage': total_cov
                })

                uncovered_pos = [ex for ex in uncovered_pos if not self.covers(best_complex, ex)]

        self.rules.sort(key=lambda r: r['coverage'], reverse=True)

    def predict_one(self, example):
        """Klasifikuje jeden príklad a vráti (predikovaná_trieda, zoznam_uplatnených_pravidiel)."""
        matched = [r for r in self.rules if self.covers(r['complex'], example)]
        if not matched:
            return self.default_class, []

        scores = {}
        for r in matched:
            scores[r['class']] = scores.get(r['class'], 0) + r['coverage']
        best_class = max(scores, key=scores.get)
        return best_class, matched

    def predict(self, df):
        preds = []
        for row in df.to_dict(orient='records'):
            pred, _ = self.predict_one(row)
            preds.append(pred)
        return preds

    def format_rule(self, rule):
        """Formátuje pravidlo do čitateľnej podoby AK ... POTOM ..."""
        parts = []
        for attr, vals in sorted(rule['complex'].items()):
            vals_sorted = sorted(list(vals))
            if len(vals_sorted) == 1:
                parts.append(f"({attr} = {vals_sorted[0]})")
            else:
                parts.append(f"({attr} IN {{{', '.join(vals_sorted)}}})")
        cond = " A ".join(parts) if parts else "VŽDY"
        return f"AK {cond} POTOM {self.target} = {rule['class']}  [pokrytie: {rule['coverage']}]"

    def export_to_json(self, filepath='aq11_model.json'):
        """Uloží natrénované pravidlá, váhy a predvolenú triedu do JSON súboru pre React."""
        serialized_rules = []
        for r in self.rules:
            serialized_rules.append({
                'class': r['class'],
                'weight': r['coverage'],
                'conditions': {attr: sorted(list(vals)) for attr, vals in r['complex'].items()}
            })

        model_data = {
            'features': self.features,
            'target': self.target,
            'default_class': self.default_class,
            'rules': serialized_rules
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Model uložený do '{filepath}' ({len(serialized_rules)} pravidiel).")

    @classmethod
    def load_from_json(cls, filepath='aq11_model.json'):
        """Načíta uložený model z JSON súboru bez nutnosti opätovného trénovania."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        model = cls(features=data['features'], target=data['target'])
        model.default_class = data['default_class']
        model.rules = [
            {
                'class': r['class'],
                'coverage': r['weight'],
                'complex': {attr: set(vals) for attr, vals in r['conditions'].items()}
            }
            for r in data['rules']
        ]
        return model