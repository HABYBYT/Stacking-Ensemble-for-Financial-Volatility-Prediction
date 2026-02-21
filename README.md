# Stacking-Ensemble-for-Financial-Volatility-Prediction
Stacking Ensemble for Financial Volatility Prediction: An Empirical Study on S&amp;P 500 with Python
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# --- Téléchargement et vérification des données ---
print("Téléchargement des données S&P 500...")
sp500 = yf.download('^GSPC', start='2000-01-01', end='2023-12-31')

if sp500.empty:
    raise ValueError("Aucune donnée téléchargée. Vérifiez le symbole ou la connexion internet.")

# La colonne 'Close' peut être un DataFrame à une colonne ; on la convertit en Series
prices = sp500['Close']
if isinstance(prices, pd.DataFrame):
    prices = prices.iloc[:, 0]
print(f"Nombre de jours de prix téléchargés : {len(prices)}")

# --- Calcul des rendements et de la volatilité cible ---
returns = prices.pct_change().dropna()
if isinstance(returns, pd.DataFrame):
    returns = returns.iloc[:, 0]
print(f"Longueur de la série des rendements : {len(returns)}")

# Volatilité réalisée annualisée sur les 21 prochains jours (environ 1 mois de trading)
window = 21
realized_vol = returns.rolling(window).std() * np.sqrt(252)
realized_vol = realized_vol.shift(-window).dropna()
returns = returns.loc[realized_vol.index]  # alignement

# --- Ingénierie des features ---
data = pd.DataFrame({'return': returns})  # rendement du jour courant

for lag in range(1, 22):
    data[f'lag_return_{lag}'] = data['return'].shift(lag)
for lag in range(1, 22):
    data[f'lag_vol_{lag}'] = realized_vol.shift(lag)
data['day_of_week'] = data.index.dayofweek
data = data.dropna()

X = data.copy()
y = realized_vol.loc[X.index]

# --- Séparation entraînement/test (chronologique) ---
split_idx = int(len(X) * 0.7)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Échantillons d'entraînement : {len(X_train)}, Échantillons de test : {len(X_test)}")

# --- Modèles de base ---
base_models = [
    ('lr', LinearRegression()),
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42))
]

# Méta-modèle
meta_model = LinearRegression()
stacking_model = StackingRegressor(estimators=base_models, final_estimator=meta_model, cv=5)

# --- Entraînement des modèles individuels ---
individual_models = [
    LinearRegression(),
    RandomForestRegressor(n_estimators=100, random_state=42),
    GradientBoostingRegressor(n_estimators=100, random_state=42)
]
names = ['Régression Linéaire', 'Forêt Aléatoire', 'Gradient Boosting']
results = {}

# Fonction de calcul du MAPE
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Éviter la division par zéro (si des valeurs nulles existent)
    non_zero = y_true != 0
    return np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100

for name, model in zip(names, individual_models):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    results[name] = {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}

# --- Entraînement du stacking ---
stacking_model.fit(X_train, y_train)
y_pred_stack = stacking_model.predict(X_test)
rmse_stack = np.sqrt(mean_squared_error(y_test, y_pred_stack))
mae_stack = mean_absolute_error(y_test, y_pred_stack)
mape_stack = mean_absolute_percentage_error(y_test, y_pred_stack)
results['Stacking'] = {'RMSE': rmse_stack, 'MAE': mae_stack, 'MAPE': mape_stack}

# --- Affichage des résultats ---
print("\nPerformance sur l'ensemble de test :")
print("-" * 60)
print(f"{'Modèle':20} {'RMSE':>8} {'MAE':>8} {'MAPE (%)':>10}")
print("-" * 60)
for name, metrics in results.items():
    print(f"{name:20} {metrics['RMSE']:8.4f} {metrics['MAE']:8.4f} {metrics['MAPE']:10.2f}")
print("-" * 60)

# --- Prévision pour le mois suivant (hors échantillon) ---
# On prend la dernière ligne disponible des features (celle du dernier jour de l'ensemble X)
last_features = X.iloc[-1:].copy()  # on garde l'index

# La prédiction correspond à la volatilité annualisée pour les 21 jours suivant cette date
forecast_vol = stacking_model.predict(last_features)[0]
forecast_date = last_features.index[0]  # date de la dernière feature

print(f"\nPrévision pour le mois suivant (à partir du {forecast_date.date()}) :")
print(f"Volatilité annualisée prévue = {forecast_vol:.4f} ({forecast_vol*100:.2f} %)")

# Optionnel : on peut aussi prédire avec les modèles individuels pour comparer
print("\nPrévisions des modèles individuels pour la même période :")
for name, model in zip(names, individual_models):
    pred = model.predict(last_features)[0]
    print(f"{name:20} : {pred:.4f} ({pred*100:.2f} %)")

# --- Graphique des valeurs réelles vs prédites (stacking) sur le test ---
plt.figure(figsize=(14, 6))
plt.plot(y_test.index, y_test.values, label='Volatilité réelle', alpha=0.7, linewidth=1)
plt.plot(y_test.index, y_pred_stack, label='Prédiction stacking', alpha=0.7, linewidth=1, linestyle='--')
plt.xlabel('Date')
plt.ylabel('Volatilité annualisée')
plt.title('Volatilité réalisée vs prédite (stacking) sur l\'ensemble de test')
plt.legend()
plt.grid(True)
plt.show()

# --- Graphique avec zoom sur la dernière année et la prévision ---
plt.figure(figsize=(14, 6))
last_year = y_test.index[-252:]  # environ une année de trading
plt.plot(last_year, y_test.loc[last_year].values, label='Volatilité réelle (dernière année)', alpha=0.7)
plt.plot(last_year, y_pred_stack[-len(last_year):], label='Prédiction stacking', alpha=0.7, linestyle='--')
# Ajouter la prévision ponctuelle
plt.scatter(forecast_date, forecast_vol, color='red', s=100, label='Prévision 1 mois', zorder=5)
plt.xlabel('Date')
plt.ylabel('Volatilité annualisée')
plt.title('Dernière année de test et prévision pour le mois suivant')
plt.legend()
plt.grid(True)
plt.show()
