import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CSV = Path("data/br_libertadores_2019_2025.csv")

def main():
    df = pd.read_csv(CSV)

    # Info básica
    print("Dimensiones:", df.shape)
    print("\nColumnas:", list(df.columns))
    print("\nSeasons disponibles:", sorted(df['season'].unique()))
    print("\nEquipos:", sorted(df['team'].unique()))

    # Resumen numérico
    print("\nDescribe numérico:\n", df[['wins','draws','losses','goals_for','goals_against','goal_diff','points_group','games']].describe())

    # Tasa de Top-8 por equipo
    top8_rate = df.groupby('team')['reached_top8'].mean().sort_values(ascending=False)
    print("\nTasa de Top-8 por equipo (0-1):\n", top8_rate)

    # Promedios por equipo (wins, goals_for, goal_diff)
    agg_team = df.groupby('team')[['wins','goals_for','goal_diff']].mean().sort_values('wins', ascending=False)
    print("\nPromedios por equipo:\n", agg_team)

    # Correlaciones simples
    corr = df[['wins','goals_for','goals_against','goal_diff','points_group','games','reached_top8']].corr(numeric_only=True)
    print("\nCorrelaciones:\n", corr)

    # (Opcional) Gráficos rápidos (puedes comentar si no quieres plots)
    plt.figure()
    top8_rate.plot(kind='bar', title='Tasa Top-8 por equipo'); plt.ylabel('Proporción'); plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/top8_por_equipo.png")
    print("\n[OK] Gráfico guardado en results/top8_por_equipo.png")

if __name__ == "__main__":
    main()
