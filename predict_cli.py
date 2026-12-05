from data_prep import discretize_patient
from aq11_model import AQ11


def interactive_mode(model):
    print("=" * 60)
    print("INTERAKTÍVNA KLASIFIKÁCIA PACIENTA (Z ULOŽENÉHO JSON MODELU)")
    print("=" * 60)

    while True:
        cmd = input("\nChceš zadať nového pacienta? (a/n): ").strip().lower()
        if cmd != 'a':
            break

        try:
            sex = input("Pohlavie (Muz / Zena): ").strip()
            age = float(input("Vek (napr. 42): "))
            gamma_gtp = float(input("gamma_GTP (pečeňový enzým, napr. 45): "))
            hemoglobin = float(input("Hemoglobín (napr. 14.5): "))
            triglyceride = float(input("Triglyceridy (napr. 160): "))
            smk = int(input("Fajčenie (1 = nefajčiar, 2 = bývalý, 3 = aktívny): "))

            patient = discretize_patient(sex, age, gamma_gtp, hemoglobin, triglyceride, smk)
            print("\nDiskretizované hodnoty pacienta:", patient)

            pred, matched_rules = model.predict_one(patient)
            vysledok_text = "PIJE ALKOHOL (Y)" if pred == 'Y' else "NEPIJE ALKOHOL (N)"
            print(f"\n>>> ZÁVER ZNALOSTNÉHO SYSTÉMU: {vysledok_text}")

            if matched_rules:
                print(f"Uplatnené pravidlá ({len(matched_rules)}):")
                for r in matched_rules[:5]:
                    print("  - " + model.format_rule(r))
            else:
                print("Žiadne pravidlo presne nepokrylo zadaný profil -> použitá predvolená trieda.")

        except ValueError:
            print("[CHYBA] Zadaj prosím platné číselné hodnoty.")


if __name__ == "__main__":
    model = AQ11.load_from_json('public/aq11_model.json')
    print(f"[INFO] Načítaných {len(model.rules)} pravidiel z 'aq11_model.json'.")
    interactive_mode(model)