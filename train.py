import time
import numpy as np
import matplotlib.pyplot as plt
from data_prep import FEATURES, TARGET, prepare_data
from aq11_model import AQ11


def evaluate_and_visualize(model, test_df):
    y_true = test_df[TARGET].tolist()
    y_pred = model.predict(test_df)

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 'Y' and p == 'Y')
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 'N' and p == 'N')
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 'N' and p == 'Y')
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 'Y' and p == 'N')

    accuracy = (tp + tn) / len(y_true) if y_true else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "=" * 60)
    print("VÝSLEDKY TESTOVANIA (AQ11)")
    print("=" * 60)
    print(f"Počet vygenerovaných pravidiel v BZ: {len(model.rules)}")
    print(f"Presnosť (Accuracy):  {accuracy * 100:.2f} %")
    print(f"Precision (trieda Y): {precision * 100:.2f} %")
    print(f"Recall (trieda Y):    {recall * 100:.2f} %")
    print(f"F1-skóre (trieda Y):  {f1 * 100:.2f} %")
    print(f"Matica zámen: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cm = np.array([[tn, fp], [fn, tp]])
    axes[0].imshow(cm, cmap='Blues')
    axes[0].set_title(f'Matica zámen (Accuracy: {accuracy*100:.1f} %)')
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(['Predikované: N', 'Predikované: Y'])
    axes[0].set_yticklabels(['Skutočné: N', 'Skutočné: Y'])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha='center', va='center',
                         color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=14, fontweight='bold')

    top_rules = model.rules[:10]
    labels = [f"P{i+1} ({r['class']})" for i, r in enumerate(top_rules)]
    coverages = [r['coverage'] for r in top_rules]
    colors = ['#2ecc71' if r['class'] == 'Y' else '#e74c3c' for r in top_rules]

    axes[1].barh(labels[::-1], coverages[::-1], color=colors[::-1])
    axes[1].set_title('Top 10 pravidiel podľa pokrytia v trénovacích dátach')
    axes[1].set_xlabel('Počet pokrytých príkladov')

    plt.tight_layout()
    plt.savefig('results/vizualizacia_aq11.png', dpi=150)
    print("[INFO] Vizualizácia uložená do 'vizualizacia_aq11.png'.")
    plt.show()


if __name__ == "__main__":
    start_time = time.time()

    # 1. Príprava dát (sample_size=None načíta celý dataset)
    train_df, test_df = prepare_data(
        csv_path='data/smoking_driking_dataset_Ver01.csv',
        sample_size=None,
        seed=42
    )

    # 2. Trénovanie AQ11
    print("\n[INFO] Generujem bázu znalostí pomocou algoritmu AQ11...")
    aq11 = AQ11(features=FEATURES, target=TARGET, maxstar=5)
    aq11.fit(train_df)
    elapsed = time.time() - start_time
    print(f"[INFO] Hotovo za {elapsed:.2f} s. Vygenerovaných pravidiel: {len(aq11.rules)}")

    # 3. Export pre React aplikáciu + záloha do TXT
    aq11.export_to_json('public/aq11_model.json')

    with open('results/baza_znalosti_aq11.txt', 'w', encoding='utf-8') as f:
        for i, rule in enumerate(aq11.rules, 1):
            f.write(f"{i}. {aq11.format_rule(rule)}\n")
    print("[INFO] Celá báza znalostí uložená do 'baza_znalosti_aq11.txt'.")

    # 4. Vyhodnotenie a grafy
    evaluate_and_visualize(aq11, test_df)
