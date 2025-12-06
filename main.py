"""
Лабораторна робота №8
Проектний практикум з прогнозування економічних показників

Автор: Ващишин Ілля Леонідович
Група: ІО-25
Варіант: 8
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose

# Налаштування matplotlib для кирилиці
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

class EconomicAnalyzer:
    """Клас для економічного аналізу часових рядів"""

    def __init__(self):
        self.data = None
        self.results = {}

    def load_excel_data(self, filename):
        """Завантаження даних з Excel файлу"""
        print(f"\nЗАВАНТАЖЕННЯ ДАНИХ: {filename}")

        try:
            df = pd.read_excel(filename)

            # Перевірка чи це Data_Set_8.xlsx з заголовками в рядках
            if 'Order Details' in str(df.iloc[0, 0]) or df.iloc[1, 0] == 'Order ID':
                print(f" Виявлено структуру з заголовками в рядках")
                df.columns = df.iloc[1]
                df = df.iloc[2:].reset_index(drop=True)

                for col in df.columns:
                    try:
                        df[col] = pd.to_numeric(df[col], errors='ignore')
                    except:
                        pass

                print(f" Дані реструктуровано")

            print(f" Файл успішно завантажено")
            print(f" Розмір: {df.shape[0]} рядків × {df.shape[1]} колонок")
            print(f" Колонки: {list(df.columns)[:10]}...")

            self.data = df
            return df

        except Exception as e:
            print(f" Помилка завантаження: {e}")
            return None

    def preliminary_analysis(self):
        """Попередній аналіз даних"""
        print("\nПОПЕРЕДНІЙ АНАЛІЗ ДАНИХ")

        if self.data is None:
            print(" Дані не завантажені!")
            return

        # Загальна інформація
        print(f"\n1. СТРУКТУРА ДАНИХ:")
        print(f"   Кількість записів: {len(self.data)}")
        print(f"   Кількість колонок: {len(self.data.columns)}")

        # Типи даних
        print(f"\n2. ТИПИ ДАНИХ:")
        print(self.data.dtypes)

        # Пропущені значення
        print(f"\n3. ПРОПУЩЕНІ ЗНАЧЕННЯ:")
        missing = self.data.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("    Пропущених значень немає")

        # Статистичний опис
        print(f"\n4. СТАТИСТИЧНИЙ ОПИС:")
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(self.data[numeric_cols].describe())

        # Перші записи
        print(f"\n5. ПЕРШІ 10 ЗАПИСІВ:")
        print(self.data.head(10))

        return self.data.describe()

    def analyze_time_series_properties(self):
        """Аналіз властивостей часового ряду"""
        print("\nАНАЛІЗ ВЛАСТИВОСТЕЙ ЧАСОВОГО РЯДУ")

        if 'Revenue' not in self.data.columns:
            print(" Колонка 'Revenue' не знайдена")
            return None

        # Тест Дікі-Фуллера на стаціонарність
        try:
            revenue_series = self.data['Revenue'].dropna()

            if len(revenue_series) < 3:
                print(" ️  Недостатньо даних для ADF тесту (потрібно мінімум 3)")
            else:
                adf_result = adfuller(revenue_series, autolag='AIC')

                print("\n1. ТЕСТ ДІКІ-ФУЛЛЕРА (перевірка стаціонарності):")
                print(f"   ADF статистика: {adf_result[0]:.4f}")
                print(f"   p-value: {adf_result[1]:.4f}")
                print(f"   Критичні значення:")
                for key, value in adf_result[4].items():
                    print(f"      {key}: {value:.4f}")

                if adf_result[1] < 0.05:
                    print("      Ряд СТАЦІОНАРНИЙ (p < 0.05)")
                else:
                    print("      Ряд НЕСТАЦІОНАРНИЙ (p >= 0.05)")
                    print("      Рекомендація: застосувати диференціювання")

        except Exception as e:
            print(f"Помилка ADF тесту: {e}")

        # Основні характеристики
        print("\n2. ОСНОВНІ ХАРАКТЕРИСТИКИ РЯДУ:")
        print(f"   Середнє: {revenue_series.mean():.2f}")
        print(f"   Медіана: {revenue_series.median():.2f}")
        print(f"   Стандартне відхилення: {revenue_series.std():.2f}")
        print(f"   Мінімум: {revenue_series.min():.2f}")
        print(f"   Максимум: {revenue_series.max():.2f}")
        print(f"   Коефіцієнт варіації: {(revenue_series.std() / revenue_series.mean() * 100):.2f}%")

        self.results['time_series_properties'] = {
            'mean': revenue_series.mean(),
            'std': revenue_series.std(),
            'is_stationary': adf_result[1] < 0.05 if len(revenue_series) >= 3 else None
        }

        return self.results['time_series_properties']

    def analyze_by_month(self):
        """Аналіз за місяцями"""
        print("\nАНАЛІЗ ЗА МІСЯЦЯМИ")
        date_col = None

        # Спочатку шукаємо колонки з 'date' або 'дата'
        for col in self.data.columns:
            col_lower = str(col).lower()
            if 'date' in col_lower or 'дата' in col_lower:
                date_col = col
                break

        # Якщо не знайшли - шукаємо інші варіанти
        if date_col is None:
            for col in self.data.columns:
                col_lower = str(col).lower()
                if any(word in col_lower for word in ['shipped', 'order']):
                    date_col = col
                    break

        if date_col is None:
            print(" Колонка з датою не знайдена")
            print(f"Доступні колонки: {list(self.data.columns)}")
            return None

        print(f" Використовуємо колонку з датою: '{date_col}'")

        # Конвертація дати
        try:
            self.data[date_col] = pd.to_datetime(self.data[date_col], errors='coerce')

            # Перевірка чи дата конвертувалась правильно
            sample_date = self.data[date_col].iloc[0]
            print(f" Приклад дати: {sample_date}")

            if sample_date.year < 2000:
                print(f"️  УВАГА: Рік {sample_date.year} виглядає підозріло!")
                print(f"   Можливо обрано неправильну колонку")

            self.data['Місяць'] = self.data[date_col].dt.to_period('M')
            self.data['Рік'] = self.data[date_col].dt.year

            valid_data = self.data.dropna(subset=['Місяць'])
            print(f" Валідних записів з датою: {len(valid_data)}")

            # Показуємо унікальні місяці
            unique_months = valid_data['Місяць'].unique()
            print(f" Унікальних місяців: {len(unique_months)}")
            print(f"   Місяці: {list(unique_months)}")

        except Exception as e:
            print(f"Помилка конвертації дати: {e}")
            return None

        # Агрегація за місяцями
        if 'Revenue' in valid_data.columns:
            agg_dict = {}
            if 'Revenue' in valid_data.columns:
                agg_dict['Revenue'] = 'sum'
            if 'Quantity' in valid_data.columns:
                agg_dict['Quantity'] = 'sum'
            if 'Shipping Fee' in valid_data.columns:
                agg_dict['Shipping Fee'] = 'sum'

            month_stats = valid_data.groupby('Місяць').agg(agg_dict).round(2)
        else:
            print("Не знайдено колонок для аналізу")
            return None

        print("\nПОКАЗНИКИ ЗА МІСЯЦЯМИ:")
        print(month_stats)

        self.results['month_stats'] = month_stats
        return month_stats

    def analyze_by_category(self):
        """Аналіз по категоріях продуктів"""
        if 'Category' not in self.data.columns:
            print("Колонка 'Category' не знайдена")
            return None

        if 'Revenue' not in self.data.columns:
            print("Колонка 'Revenue' не знайдена")
            return None

        category_stats = self.data.groupby('Category').agg({
            'Revenue': ['sum', 'mean', 'count'],
            'Quantity': 'sum',
            'Unit Price': 'mean'
        }).round(2)

        # Спрощення назв колонок
        category_stats.columns = ['Revenue_сума', 'Revenue_середнє', 'Кількість_замовлень',
                                   'Кількість_товарів', 'Середня_ціна']

        print("\nСТАТИСТИКА ПО КАТЕГОРІЯХ:")
        print(category_stats)

        self.results['category_stats'] = category_stats
        return category_stats

    def analyze_by_region(self):
        """Аналіз по регіонах"""
        if 'Region' not in self.data.columns:
            print("Колонка 'Region' не знайдена")
            return None

        region_stats = self.data.groupby('Region').agg({
            'Revenue': ['sum', 'mean', 'count'],
            'Quantity': 'sum'
        }).round(2)

        region_stats.columns = ['Revenue_сума', 'Revenue_середнє', 'Кількість_замовлень',
                                'Кількість_товарів']

        print("\nСТАТИСТИКА ПО РЕГІОНАХ:")
        print(region_stats)

        # Збереження
        region_stats.to_csv('region_analysis.csv', encoding='utf-8-sig')
        print("\nФайл збережено: region_analysis.csv")

        self.results['region_stats'] = region_stats
        return region_stats

    def find_top_products(self):
        """Пошук топ продуктів"""
        if 'Product Name' not in self.data.columns or 'Revenue' not in self.data.columns:
            print("Необхідні колонки не знайдені")
            return None

        top_products = self.data.groupby('Product Name')['Revenue'].sum().sort_values(ascending=False).head(5)

        print("\nТОП-5 ПРОДУКТІВ ЗА ВИРУЧКОЮ:")
        for i, (product, revenue) in enumerate(top_products.items(), 1):
            print(f"  {i}. {product}: {revenue:.2f}")

        # Збереження
        top_products.to_csv('top_products.csv', encoding='utf-8-sig')
        print("\nФайл збережено: top_products.csv")

        self.results['top_products'] = top_products
        return top_products

    def build_mnk_model(self, y_data, x_data=None, degree=2):
        """Побудова поліноміальної моделі МНК"""
        print("\nПОБУДОВА МОДЕЛІ МНК")

        # Підготовка даних
        y = np.array(y_data)
        if x_data is None:
            x = np.arange(len(y))
        else:
            x = np.array(x_data)

        # Видалення NaN
        mask = ~np.isnan(y)
        x = x[mask]
        y = y[mask]

        # Перевірка достатності даних
        if len(x) < 2:
            print(f"\nНедостатньо даних для побудови моделі (потрібно мінімум 2, є {len(x)})")
            return None

        # Автоматичне зменшення ступеня полінома
        if len(x) <= degree:
            degree = max(1, len(x) - 1)
            print(f"Ступінь полінома зменшено до {degree} через малу кількість даних")

        # Побудова моделі
        try:
            coeffs = np.polyfit(x, y, degree)
            poly_model = np.poly1d(coeffs)

            # Оцінка якості
            y_pred = poly_model(x)

            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

            mae = np.mean(np.abs(y - y_pred))
            rmse = np.sqrt(np.mean((y - y_pred) ** 2))

            print(f"\nКоефіцієнти полінома:")
            for i, coef in enumerate(coeffs):
                print(f"  c{len(coeffs)-i-1} = {coef:.6f}")

            print(f"\nЯкість моделі МНК:")
            print(f"  • R² = {r2:.4f}")
            print(f"  • MAE = {mae:.4f}")
            print(f"  • RMSE = {rmse:.4f}")

            return {
                'method': 'МНК',
                'coefficients': coeffs,
                'model': poly_model,
                'x': x,
                'y': y,
                'y_pred': y_pred,
                'r2': r2,
                'mae': mae,
                'rmse': rmse
            }

        except Exception as e:
            print(f"\nПомилка побудови моделі: {e}")
            return None

    def build_exponential_smoothing_model(self, y_data):
        """Побудова моделі експоненційного згладжування"""
        print("\nПОБУДОВА МОДЕЛІ ЕКСПОНЕНЦІЙНОГО ЗГЛАДЖУВАННЯ")

        try:
            y = np.array(y_data)
            y = y[~np.isnan(y)]

            if len(y) < 3:
                print(f"Недостатньо даних для ES (потрібно мінімум 3, є {len(y)})")
                return None

            # Побудова моделі
            model_es = ExponentialSmoothing(
                y,
                trend='add',
                seasonal=None,
                initialization_method="estimated"
            ).fit()

            # Передбачення на історичних даних
            y_pred = model_es.fittedvalues

            # Оцінка якості
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

            mae = np.mean(np.abs(y - y_pred))
            rmse = np.sqrt(np.mean((y - y_pred) ** 2))

            print(f"\nПараметри моделі:")
            print(f"   Альфа (рівень): {model_es.params['smoothing_level']:.4f}")
            print(f"   Бета (тренд): {model_es.params['smoothing_trend']:.4f}")

            print(f"\nЯкість моделі ES:")
            print(f"   R² = {r2:.4f}")
            print(f"   MAE = {mae:.4f}")
            print(f"   RMSE = {rmse:.4f}")

            return {
                'method': 'ES',
                'model': model_es,
                'x': np.arange(len(y)),
                'y': y,
                'y_pred': y_pred,
                'r2': r2,
                'mae': mae,
                'rmse': rmse
            }

        except Exception as e:
            print(f"\nПомилка побудови ES моделі: {e}")
            return None

    def forecast(self, model_result, periods=6):
        """Прогнозування на майбутні періоди (ВИПРАВЛЕНО)"""
        print(f"\nПРОГНОЗУВАННЯ НА {periods} ПЕРІОДІВ")

        x = model_result['x']

        # Прогноз залежно від методу
        if model_result['method'] == 'МНК':
            model = model_result['model']
            x_future = np.arange(x[-1] + 1, x[-1] + 1 + periods)
            y_forecast = model(x_future)
            y_forecast = np.maximum(0, y_forecast)

        elif model_result['method'] == 'ES':
            model = model_result['model']
            x_future = np.arange(x[-1] + 1, x[-1] + 1 + periods)
            y_forecast = model.forecast(periods)
            y_forecast = np.maximum(0, y_forecast)
        else:
            print(f"Невідомий метод: {model_result['method']}")
            return None, None

        print(f"\nПрогнозні значення ({model_result['method']}):")
        for i, (x_val, y_val) in enumerate(zip(x_future, y_forecast), 1):
            print(f"  Період {i}: {y_val:.2f}")

        return x_future, y_forecast

    def compare_models(self, mnk_result, es_result):
        """Порівняння моделей МНК та ES"""
        print("\nПОРІВНЯННЯ МОДЕЛЕЙ МНК vs ES")

        if mnk_result is None or es_result is None:
            print("Одна з моделей не побудована")
            return

        print("\n=====================================")
        print("  Метрика    |   МНК    |    ES    ")
        print("=====================================")
        print(f"  R²         | {mnk_result['r2']:7.4f} | {es_result['r2']:7.4f}  ")
        print(f"  MAE        | {mnk_result['mae']:7.2f}  | {es_result['mae']:7.2f}  ")
        print(f"  RMSE       | {mnk_result['rmse']:7.2f} | {es_result['rmse']:7.2f}  ")
        print("=====================================")

    def visualize_comprehensive_analysis(self):
        """Комплексна візуалізація всіх аналізів"""
        print("\nКОМПЛЕКСНА ВІЗУАЛІЗАЦІЯ")

        try:
            fig, axes = plt.subplots(2, 3, figsize=(20, 12))

            # Графік 1: Revenue по замовленнях
            if 'Order ID' in self.data.columns and 'Revenue' in self.data.columns:
                axes[0, 0].plot(self.data['Order ID'], self.data['Revenue'], 'o-',
                               linewidth=2, markersize=6)
                axes[0, 0].set_xlabel('Order ID')
                axes[0, 0].set_ylabel('Revenue')
                axes[0, 0].set_title('Revenue по замовленнях')
                axes[0, 0].grid(True, alpha=0.3)

            # Графік 2: Гістограма Revenue
            if 'Revenue' in self.data.columns:
                axes[0, 1].hist(self.data['Revenue'], bins=10, edgecolor='black',
                               color='steelblue')
                axes[0, 1].set_xlabel('Revenue')
                axes[0, 1].set_ylabel('Частота')
                axes[0, 1].set_title('Розподіл Revenue')
                axes[0, 1].grid(True, alpha=0.3)

            # Графік 3: Revenue по категоріях
            if 'Category' in self.data.columns and 'Revenue' in self.data.columns:
                category_revenue = self.data.groupby('Category')['Revenue'].sum()
                axes[0, 2].bar(range(len(category_revenue)), category_revenue.values,
                              color='green', edgecolor='darkgreen')
                axes[0, 2].set_xticks(range(len(category_revenue)))
                axes[0, 2].set_xticklabels(category_revenue.index, rotation=45, ha='right')
                axes[0, 2].set_ylabel('Total Revenue')
                axes[0, 2].set_title('Revenue по категоріях')
                axes[0, 2].grid(True, alpha=0.3)

            # Графік 4: Quantity vs Revenue
            if 'Quantity' in self.data.columns and 'Revenue' in self.data.columns:
                axes[1, 0].scatter(self.data['Quantity'], self.data['Revenue'],
                                  alpha=0.6, s=100, color='orange')
                axes[1, 0].set_xlabel('Quantity')
                axes[1, 0].set_ylabel('Revenue')
                axes[1, 0].set_title('Залежність Revenue від Quantity')
                axes[1, 0].grid(True, alpha=0.3)

            # Графік 5: Revenue по регіонах
            if 'Region' in self.data.columns and 'Revenue' in self.data.columns:
                region_revenue = self.data.groupby('Region')['Revenue'].sum().sort_values(ascending=False)
                axes[1, 1].barh(range(len(region_revenue)), region_revenue.values,
                               color='purple', edgecolor='black')
                axes[1, 1].set_yticks(range(len(region_revenue)))
                axes[1, 1].set_yticklabels(region_revenue.index)
                axes[1, 1].set_xlabel('Total Revenue')
                axes[1, 1].set_title('Revenue по регіонах')
                axes[1, 1].grid(True, alpha=0.3)

            # Графік 6: Топ продуктів
            if 'top_products' in self.results:
                top_prod = self.results['top_products']
                axes[1, 2].barh(range(len(top_prod)), top_prod.values, color='coral')
                axes[1, 2].set_yticks(range(len(top_prod)))
                axes[1, 2].set_yticklabels([name[:20] + '...' if len(name) > 20 else name
                                           for name in top_prod.index])
                axes[1, 2].set_xlabel('Revenue')
                axes[1, 2].set_title('ТОП-5 продуктів')
                axes[1, 2].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Data_Set_8_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
            print("Графік збережено: Data_Set_8_comprehensive_analysis.png")
            plt.close()

        except Exception as e:
            print(f"\nПомилка візуалізації: {e}")

    def visualize_forecast(self, model_result, x_future, y_forecast, title="Прогноз"):
        """Візуалізація одного прогнозу"""
        try:
            plt.figure(figsize=(14, 7))

            x = model_result['x']
            y = model_result['y']
            y_pred = model_result['y_pred']

            # Реальні дані
            plt.plot(x, y, 'o', label='Реальні дані', markersize=8, alpha=0.7, color='blue')

            # Модель
            method = model_result.get('method', 'МНК')
            plt.plot(x, y_pred, '-', label=f'Модель {method}', linewidth=2, color='green')

            # Прогноз
            plt.plot(x_future, y_forecast, '--', label='Прогноз',
                    linewidth=2, color='red')
            plt.plot(x_future, y_forecast, 'o', markersize=10, color='red')

            plt.xlabel('Період')
            plt.ylabel('Revenue')
            plt.title(f'{title} (R² = {model_result["r2"]:.4f})')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            filename = f'{title.replace(" ", "_")}_forecast.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"\nГрафік збережено: {filename}")
            plt.close()

        except Exception as e:
            print(f"\nПомилка візуалізації: {e}")

    def visualize_forecast_comparison(self, mnk_result, es_result, mnk_forecast, es_forecast):
        """Візуалізація порівняння прогнозів МНК vs ES"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(18, 6))

            # Графік 1: МНК
            if mnk_result and mnk_forecast:
                x_mnk, y_forecast_mnk = mnk_forecast
                axes[0].plot(mnk_result['x'], mnk_result['y'], 'o',
                            label='Реальні дані', markersize=8, color='blue')
                axes[0].plot(mnk_result['x'], mnk_result['y_pred'], '-',
                            label='Модель МНК', linewidth=2, color='green')
                axes[0].plot(x_mnk, y_forecast_mnk, '--',
                            label='Прогноз', linewidth=2, color='red')
                axes[0].plot(x_mnk, y_forecast_mnk, 'o', markersize=10, color='red')
                axes[0].set_xlabel('Період')
                axes[0].set_ylabel('Revenue')
                axes[0].set_title(f'МНК прогноз (R² = {mnk_result["r2"]:.4f})')
                axes[0].legend()
                axes[0].grid(True, alpha=0.3)

            # Графік 2: ES
            if es_result and es_forecast:
                x_es, y_forecast_es = es_forecast
                axes[1].plot(es_result['x'], es_result['y'], 'o',
                            label='Реальні дані', markersize=8, color='blue')
                axes[1].plot(es_result['x'], es_result['y_pred'], '-',
                            label='Модель ES', linewidth=2, color='purple')
                axes[1].plot(x_es, y_forecast_es, '--',
                            label='Прогноз', linewidth=2, color='orange')
                axes[1].plot(x_es, y_forecast_es, 'o', markersize=10, color='orange')
                axes[1].set_xlabel('Період')
                axes[1].set_ylabel('Revenue')
                axes[1].set_title(f'ES прогноз (R² = {es_result["r2"]:.4f})')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('Forecast_Comparison_MNK_vs_ES.png', dpi=300, bbox_inches='tight')
            print("Графік збережено: Forecast_Comparison_MNK_vs_ES.png")
            plt.close()

        except Exception as e:
            print(f"\nПомилка візуалізації: {e}")


def main():
    """Головна функція"""
    analyzer = EconomicAnalyzer()

    # 1. Завантаження даних
    df = analyzer.load_excel_data('Data_Set_8.xlsx')

    if df is None:
        print("\nПОМИЛКА: Не вдалося завантажити файл Data_Set_8.xlsx")
        print("Переконайтесь, що файл знаходиться в тій же папці що й скрипт")
        return

    # 2. Попередній аналіз
    analyzer.preliminary_analysis()

    # 3. Аналіз властивостей часового ряду
    analyzer.analyze_time_series_properties()

    # 4. Аналіз за місяцями (ВИПРАВЛЕНО)
    month_stats = analyzer.analyze_by_month()

    # 5. Аналіз по категоріях
    category_stats = analyzer.analyze_by_category()

    # 6. Аналіз по регіонах
    region_stats = analyzer.analyze_by_region()

    # 7. Топ продуктів
    top_products = analyzer.find_top_products()

    # 8. Комплексна візуалізація
    analyzer.visualize_comprehensive_analysis()

    # 9. Побудова МНК моделі та прогнозування
    if 'Revenue' in df.columns and len(df) >= 3:
        # Модель МНК
        mnk_result = analyzer.build_mnk_model(
            df['Revenue'].values,
            degree=2
        )

        if mnk_result:
            # Прогноз на 6 періодів
            x_future, y_forecast = analyzer.forecast(mnk_result, periods=6)

            # Візуалізація
            analyzer.visualize_forecast(mnk_result, x_future, y_forecast, "Прогноз Revenue МНК")

        es_result = analyzer.build_exponential_smoothing_model(df['Revenue'].values)

        if es_result:
            x_future_es, y_forecast_es = analyzer.forecast(es_result, periods=6)

            # Порівняння
            if mnk_result and es_result:
                analyzer.compare_models(mnk_result, es_result)
                analyzer.visualize_forecast_comparison(
                    mnk_result, es_result,
                    (x_future, y_forecast),
                    (x_future_es, y_forecast_es)
                )

    # ПІДСУМКИ
    print("\nАНАЛІЗ ЗАВЕРШЕНО УСПІШНО!")

    print("\n ЗГЕНЕРОВАНІ ФАЙЛИ:")
    print("\n  1. region_analysis.csv - аналіз по регіонах")
    print("  2. top_products.csv - топ-5 продуктів за виручкою")
    print("  3. Data_Set_8_comprehensive_analysis.png - комплексна візуалізація (6 графіків)")
    print("  4. Прогноз_Revenue_МНК_forecast.png - прогноз МНК на 6 періодів")

if __name__ == "__main__":
    main()