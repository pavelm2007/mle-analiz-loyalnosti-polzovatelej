"""Загрузка, предобработка и анализ данных Яндекс Афиши (спринты 6–7)."""

import os

import pandas as pd
import phik  # noqa: F401 – регистрирует DataFrame.phik_matrix

# Запрос из урока проекта «Выгрузка данных с помощью SQL»
ORDERS_QUERY = """
SELECT p.order_id,
       p.user_id,
       p.created_dt_msk AS order_ts,
       p.created_ts_msk AS order_time,
       p.tickets_count,
       p.revenue,
       p.currency_code,
       p.device_type_canonical,
       p.service_name,
       p.event_id,
       e.event_type_main,
       e.event_type_description,
       p.age_limit,
       v.venue_name,
       v.address,
       c.city_name,
       r.region_name,
       (created_dt_msk::date - LAG(created_dt_msk::date)
            OVER (PARTITION BY p.user_id ORDER BY p.created_dt_msk)) AS days_since_prev
FROM afisha.purchases AS p
JOIN afisha.events AS e ON p.event_id = e.event_id
JOIN afisha.venues AS v ON e.venue_id = v.venue_id
JOIN afisha.city AS c ON e.city_id = c.city_id
JOIN afisha.regions AS r ON c.region_id = r.region_id
WHERE e.event_type_main <> 'фильм'
  AND p.device_type_canonical IN ('mobile', 'desktop')
"""

# Содержательные поля заказа: повторы по ним не ловятся полными дублями строк
CONTENT_COLS = ['user_id', 'order_time', 'event_id', 'device_type_canonical',
                'service_name', 'revenue', 'currency_code', 'tickets_count']

KZT_URL = 'https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv'

Z_CRIT = 1.64   # критическое значение z для alpha = 0.05, односторонний тест


class DataProcessor:
    """Загружает сырые данные, чистит их и считает профили, Retention и корреляции."""

    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.orders_file = os.path.join(data_dir, 'afisha_orders.csv')
        self.kzt_file = os.path.join(data_dir, 'final_tickets_tenge_df.csv')
        self.df = None          # заказы после предобработки
        self.profile = None    # профили пользователей
        self.kzt_rate = None

    # --- Задача 3.1: загрузка и предобработка ---

    def load_orders(self, load_from_db=False):
        """Заказы: из БД (и сохраняем в CSV) или из локальной выгрузки."""
        if load_from_db:
            import psycopg2

            conn = psycopg2.connect(
                host=os.getenv('DB_HOST'),
                port=os.getenv('DB_PORT'),
                dbname=os.getenv('DB_NAME'),
                user=os.getenv('DB_USER'),
                password=os.getenv('DB_PASSWORD'),
            )
            try:
                self.df = pd.read_sql_query(ORDERS_QUERY, conn)
            finally:
                conn.close()
            self.df.to_csv(self.orders_file, index=False)
            print(f'Данные выгружены из БД и сохранены в {self.orders_file}')
        else:
            self.df = pd.read_csv(self.orders_file,
                                  parse_dates=['order_ts', 'order_time'])
            print(f'Данные загружены из локального файла {self.orders_file}')

    def load_kzt_rate(self, load_from_url=False):
        """Курс тенге к рублю за 2024 год; курс дан за `nominal` тенге."""
        if load_from_url:
            self.kzt_rate = pd.read_csv(KZT_URL, parse_dates=['data'])
            self.kzt_rate.to_csv(self.kzt_file, index=False)
            print(f'Курс тенге скачан по ссылке {KZT_URL} и сохранён в {self.kzt_file}')
        else:
            self.kzt_rate = pd.read_csv(self.kzt_file, parse_dates=['data'])
            print(f'Курс тенге загружен из {self.kzt_file}')
        self.kzt_rate['rate_rub_per_kzt'] = (self.kzt_rate['curs']
                                             / self.kzt_rate['nominal'])

    def preprocess(self):
        """Конвертация валют, возвраты, выбросы по чеку и неявные дубликаты."""
        df = self.df
        df['order_date'] = df['order_ts'].dt.normalize()
        rate = self.kzt_rate[['data', 'rate_rub_per_kzt']]
        df = df.merge(rate, left_on='order_date', right_on='data',
                      how='left').drop(columns='data')

        kzt = df['currency_code'] == 'kzt'
        df['revenue_rub'] = df['revenue']
        df.loc[kzt, 'revenue_rub'] = (df.loc[kzt, 'revenue']
                                      * df.loc[kzt, 'rate_rub_per_kzt'])
        print('Перевод в рубли. Пропусков в revenue_rub:', df['revenue_rub'].isna().sum())

        # Возвраты – не покупки
        rows = len(df)
        df = df[df['revenue_rub'] >= 0]
        print('Убрано возвратов:', rows - len(df),
              f'({round((rows - len(df)) / rows * 100, 2)}% заказов)')

        # Верхний 1% чеков перекашивает средние
        rev_p99 = df['revenue_rub'].quantile(0.99)
        rows = len(df)
        df = df[df['revenue_rub'] <= rev_p99]
        print('Убрано выбросов выше p99 =', round(rev_p99, 1), '₽:',
              rows - len(df), f'({round((rows - len(df)) / rows * 100, 2)}% заказов)')

        # Неявные дубликаты: одинаковые заказы с разными order_id
        dup = df.duplicated(subset=CONTENT_COLS, keep='first')
        df = df[~dup].reset_index(drop=True)
        print('Убрано неявных дубликатов:', int(dup.sum()))

        self.df = df.sort_values('order_time').reset_index(drop=True)
        print('Итог предобработки:', len(df), 'заказов |',
              df['user_id'].nunique(), 'пользователей')

    # --- Задача 3.2: профили, Retention, гипотезы, корреляции ---

    def build_profiles(self):
        """Профиль пользователя по всей истории + отсев аномально активных."""
        df = self.df
        profile = df.groupby('user_id').agg(
            first_order_dt=('order_ts', 'first'),
            last_order_dt=('order_ts', 'last'),
            first_device=('device_type_canonical', 'first'),
            first_region=('region_name', 'first'),
            first_event_type=('event_type_main', 'first'),
            orders_count=('order_id', 'count'),
            avg_revenue_rub=('revenue_rub', 'mean'),
        ).reset_index()

        # Средний интервал между заказами (для 2+ заказов); через map значения
        # ложатся по user_id, а не по индексу строк
        gaps = df.groupby('user_id')['order_time'].diff()
        mean_gap = (df.assign(gap=gaps).groupby('user_id')['gap']
                    .apply(lambda g: g.mean().total_seconds() / 86400))
        profile['avg_gap_days'] = profile['user_id'].map(mean_gap)
        profile['is_two'] = (profile['orders_count'] >= 2).astype(int)

        # Аномально активные (тысячи заказов за 5 месяцев) перекашивают средние;
        # причина активности по этим данным не определяется
        orders_p99 = profile['orders_count'].quantile(0.99)
        heavy = profile['orders_count'] > orders_p99
        print('Убрано аномально активных (> p99 =', orders_p99, 'заказов):',
              int(heavy.sum()), 'пользователей |',
              int(profile.loc[heavy, 'orders_count'].sum()), 'заказов')

        self.profile = profile[~heavy].reset_index(drop=True)
        self.df = df[~df['user_id'].isin(profile.loc[heavy, 'user_id'])]
        return self.profile

    def segment_stats(self, feature):
        """Число пользователей и доля сегмента по признаку первого заказа."""
        seg = self.profile[feature].value_counts().rename('users')
        return pd.DataFrame({'users': seg,
                             'share, %': (seg / len(self.profile) * 100).round(1)})

    def retention_by_segment(self, feature, min_users=100):
        """Retention (доля вернувшихся, is_two) по сегментам признака.

        Сегменты меньше `min_users` не показываем: их доли нестабильны.
        """
        seg = (self.profile.groupby(feature)
               .agg(users=('user_id', 'count'), return_rate=('is_two', 'mean')))
        seg['return_rate, %'] = (seg['return_rate'] * 100).round(1)
        seg = seg.sort_values('users', ascending=False)
        return seg[seg['users'] >= min_users][['users', 'return_rate, %']]

    def retention_by_weekday(self):
        """Retention по дню недели первой покупки."""
        weekday = self.profile['first_order_dt'].dt.day_of_week
        names = ['пн', 'вт', 'ср', 'чт', 'пт', 'сб', 'вс']
        return self.retention_by_segment(weekday.rename('first_weekday')
                                         .map(dict(enumerate(names))), min_users=0)

    @staticmethod
    def two_proportion_ztest(a, b):
        """Односторонняя z-статистика разности долей H1: доля `a` выше доли `b`."""
        p_a, p_b = a.mean(), b.mean()
        p_pool = (a.sum() + b.sum()) / (len(a) + len(b))
        se = (p_pool * (1 - p_pool) * (1 / len(a) + 1 / len(b))) ** 0.5
        return (p_a - p_b) / se

    def test_hypotheses(self):
        """Гипотезы шага 4.1.3; возвращает словарь название -> (z, текст)."""
        profile = self.profile
        two = profile['is_two']

        # 1: первый заказ на спорт vs концерты – у спорта доля возврата выше?
        z1 = self.two_proportion_ztest(
            two[profile['first_event_type'] == 'спорт'],
            two[profile['first_event_type'] == 'концерты'])

        # 2: в активных регионах (число пользователей >= медианы по регионам)
        # доля возврата выше, чем в менее активных
        users_per_region = profile['first_region'].value_counts()
        big = users_per_region[users_per_region >= users_per_region.median()].index
        in_big = profile['first_region'].isin(big)
        z2 = self.two_proportion_ztest(two[in_big], two[~in_big])

        result = {}
        for name, z in [('спорт vs концерты', z1), ('активные vs прочие регионы', z2)]:
            verdict = ('отвергаем H0: доля возврата значимо выше'
                       if z > Z_CRIT else 'не отвергаем H0: значимой разницы нет')
            result[name] = (z, verdict)
        return result

    def retention_by_first_revenue(self):
        """Retention по диапазону выручки первого заказа (гипотеза Б)."""
        df = self.df
        firsts = df[df.groupby('user_id').cumcount() == 0].set_index('user_id')
        rev_seg = pd.cut(firsts['revenue_rub'],
                         bins=[0, 150, 500, 1000, float('inf')],
                         labels=['0–150 ₽', '151–500 ₽', '501–1000 ₽', '1000+ ₽'])
        # склеиваем по user_id: заказы и профиль отсортированы по-разному
        check = pd.concat([rev_seg.rename('first_revenue'),
                           self.profile.set_index('user_id')['is_two']], axis=1)
        ret = (check.groupby('first_revenue', observed=True)['is_two']
               .agg(users='count', rate='mean'))
        ret['rate'] = (ret['rate'] * 100).round(1)
        return ret.rename(columns={'rate': 'return_rate, %'})

    def time_to_second_order(self):
        """Срок до второго заказа в днях (только вернувшиеся)."""
        df = self.df
        rank = df.groupby('user_id').cumcount()   # 0 – первый заказ, 1 – второй
        firsts = df[rank == 0].set_index('user_id')['order_ts']
        seconds = df[rank == 1].set_index('user_id')['order_ts']
        return (seconds - firsts).dt.days.dropna()

    def correlation_analysis(self):
        """Матрицы phi_k: признаками профиля против числа заказов и его сегмента."""
        profile = self.profile
        features = profile[['first_event_type', 'first_device', 'first_region',
                            'avg_revenue_rub', 'avg_gap_days', 'orders_count']].copy()
        features['first_weekday'] = profile['first_order_dt'].dt.day_of_week
        for col in ['first_event_type', 'first_device', 'first_region']:
            features[col] = features[col].astype('category')
        interval_cols = ['first_weekday', 'avg_revenue_rub', 'avg_gap_days',
                         'orders_count']

        by_count = features.phik_matrix(interval_cols=interval_cols)['orders_count']

        features['orders_segment'] = pd.cut(
            profile['orders_count'], bins=[0, 1, 2, 4, float('inf')],
            labels=['1 заказ', '2 заказа', '3–4 заказа', '5+ заказов']).astype('category')
        by_segment = features.phik_matrix(
            interval_cols=interval_cols)['orders_segment']
        # orders_count не показываем: сегмент построен прямо из него
        by_segment = by_segment.drop(['orders_count', 'orders_segment'])

        return pd.DataFrame({'phi_k с orders_count': by_count.round(3),
                             'phi_k с orders_segment': by_segment.round(3)})
