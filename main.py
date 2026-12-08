"""Точка входа: загрузка данных, предобработка, анализ и итоговый отчёт."""

from pathlib import Path

from dotenv import load_dotenv

from src.processing import DataProcessor

load_dotenv(Path(__file__).parent / '.env')

# True – читаем из БД и сохраняем в data/, False – из локальной выгрузки
LOAD_FROM_DB = False

# True – качаем курс тенге по ссылке и сохраняем в data/, False – из локального файла
DOWNLOAD_KZT = False


def print_report(p):
    """Краткий итоговый отчёт по результатам анализа."""
    df, profile = p.df, p.profile
    retention = profile['is_two'].mean() * 100
    by_device = p.retention_by_segment('first_device', min_users=0)
    desktop = by_device.loc['desktop', 'return_rate, %']
    mobile = by_device.loc['mobile', 'return_rate, %']
    time_to_second = p.time_to_second_order()

    print('\n' + '=' * 70)
    print('ИТОГОВЫЙ ОТЧЁТ: Яндекс Афиша, июнь–октябрь 2024')
    print('=' * 70)

    print('\n1. Данные')
    print('   Период заказов: с', df['order_ts'].min().date(),
          'по', df['order_ts'].max().date())
    print('   Заказов после предобработки:', len(df),
          '| пользователей:', len(profile))
    print('   Выручка после предобработки:', round(df['revenue_rub'].sum() / 1e6, 1),
          'млн ₽ | средний чек:', round(df['revenue_rub'].mean(), 1), '₽')
    print('   Подготовка: тенге переведён в рубли по курсу на дату заказа,')
    print('   убраны возвраты, 1% самых дорогих заказов (выше p99) и неявные')
    print('   дубликаты; исключены аномально активные аккаунты (> p99 заказов).')

    print('\n2. Профиль пользователя')
    print('   Медиана числа заказов:', int(profile['orders_count'].median()))
    print('   Доля вернувшихся (2+ заказа):', round(retention, 1), '%')
    print('   Медиана среднего интервала между заказами:',
          round(profile['avg_gap_days'].median(), 1), 'дн.')

    print('\n3. Точки входа (первый заказ)')
    for feature, title in [('first_event_type', 'тип мероприятия'),
                           ('first_device', 'устройство'),
                           ('first_region', 'регион')]:
        top = p.segment_stats(feature).head(2)
        print(f'   {title}: ' + ', '.join(
            f'{idx} – {row["share, %"]}%' for idx, row in top.iterrows()))

    print('\n4. Retention по сегментам (сегменты от 100 чел.)')
    print(f'   Средний уровень: {round(retention, 1)}%')
    print(f'   Устройство: desktop {desktop}% vs mobile {mobile}% '
          f'– самый заметный сигнал')
    by_type = p.retention_by_segment('first_event_type')
    print('   Тип мероприятия: ' + ', '.join(
        f'{idx} {row["return_rate, %"]}%' for idx, row in by_type.iterrows()))
    weekday = p.retention_by_weekday()
    print(f'   День недели: разброс {weekday["return_rate, %"].min()}–'
          f'{weekday["return_rate, %"].max()}% – заметного влияния нет')

    print('\n5. Проверка гипотез (z-тест долей, alpha = 0.05, критическое z = 1.64)')
    for name, (z, verdict) in p.test_hypotheses().items():
        print(f'   {name}: z = {z:.2f} – {verdict}')

    print('\n6. Сроки возврата (вернувшиеся пользователи)')
    print('   Медиана срока до второго заказа:', time_to_second.median(), 'дн.')
    for days in [7, 30]:
        share = (time_to_second <= days).mean() * 100
        print(f'   Вернулись в течение {days} дн.: {round(share, 1)}%')
    print('   Retention по чеку первого заказа:')
    for idx, row in p.retention_by_first_revenue().iterrows():
        print(f'      {idx}: {row["return_rate, %"]}% ({int(row["users"])} чел.)')

    print('\n7. Корреляционный анализ (phi_k)')
    corr = p.correlation_analysis()
    for feature, row in corr.drop('orders_count').iterrows():
        print(f'   {feature}: с числом заказов {row.iloc[0]}, '
              f'с сегментом числа заказов {row.iloc[1]}')
    print('   Число заказов связано с поведением пользователя (интервалы, чек),')
    print('   а не с признаками первого заказа; phi_k не показывает направление.')

    print('\n8. Рекомендации')
    print('   - Мобильное приложение: 83% входят через mobile, но возвращаются')
    print(f'     реже ({mobile}% против {desktop}% на desktop) – первый кандидат')
    print('     на доработку сценария повторной покупки.')
    print('   - Напоминать в первую неделю после заказа:',
          round((time_to_second <= 7).mean() * 100, 1),
          '% вернувшихся делают второй заказ в течение 7 дней.')
    print('   - Концерты как основная точка входа (44%): удержание на среднем')
    print('     уровне, продвигать смежные категории – театр и выставки.')
    print('   - Сегментировать рассылки по поведению (частота и средний чек),')
    print('   а не по дню недели и типу первого мероприятия.')


def main():
    p = DataProcessor()
    p.load_orders(load_from_db=LOAD_FROM_DB)
    p.load_kzt_rate(load_from_url=DOWNLOAD_KZT)
    p.preprocess()
    p.build_profiles()
    print_report(p)


if __name__ == '__main__':
    main()
