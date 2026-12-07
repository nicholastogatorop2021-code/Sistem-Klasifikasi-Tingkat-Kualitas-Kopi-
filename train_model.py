import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


def main():
    df = pd.read_csv("dataset_kualitas_biji_kopi.csv")

    feature_cols = [
        "ukuran_biji",
        "kadar_air",
        "jumlah_defect",
        "skor_flavor",
        "densitas_gr_ml",
        "warna_biji_skor"
    ]
    X = df[feature_cols]
    y = df["tingkat_kualitas"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Akurasi Model Decision Tree Kualitas Kopi: {acc * 100:.2f}%")
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_test, y_pred))

    model_bundle = {
        "model": clf,
        "feature_cols": feature_cols,
        "classes": list(clf.classes_),
        "accuracy": acc
    }
    joblib.dump(model_bundle, "model_decision_tree_kualitas_kopi.joblib")

    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    plt.figure(figsize=(7.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrBr", xticklabels=clf.classes_, yticklabels=clf.classes_)
    plt.title(f"Confusion Matrix - Klasifikasi Kualitas Kopi (Akurasi: {acc*100:.1f}%)", fontweight="bold")
    plt.xlabel("Prediksi Model")
    plt.ylabel("Aktual")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=True)
    plt.figure(figsize=(8, 4.8))
    importances.plot(kind="barh", color="#6f4e37")
    plt.title("Feature Importance - Karakteristik Biji Kopi (Decision Tree)", fontweight="bold")
    plt.xlabel("Tingkat Kepentingan Fitur")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(20, 10))
    plot_tree(
        clf,
        feature_names=feature_cols,
        class_names=list(clf.classes_),
        filled=True,
        rounded=True,
        fontsize=9
    )
    plt.title("Visualisasi Pohon Keputusan (Decision Tree) Kualitas Biji Kopi", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("pohon_keputusan_kualitas_kopi.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
