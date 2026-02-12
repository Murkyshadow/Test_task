import pandas as pd
# from sklearn.datasets import fetch_california_housing
import seaborn as sns
from typing import Any, Literal, Callable
import logging


class DataPreprocessor:
    """
    Класс для очистки и трансформации табличных данных в формате pandas DataFrame.
    """

    def __init__(self, dataframe: pd.DataFrame):
        """
        Инициализация класса с pandas DataFrame.
        :param dataframe: Исходные данные для обработки
        """
        self.logger = logging.getLogger(f'DataPreprocessor_{id(self)}')
        self.logger.setLevel(logging.INFO)
        self.logger.addHandler(logging.StreamHandler())

        if not type(dataframe) == pd.DataFrame:
            raise TypeError(f"Ожидался pandas DataFrame, получен {type(dataframe).__name__}")

        if dataframe.empty:
            raise ValueError("DataFrame не может быть пустым")

        self.dataframe = dataframe

    def remove_missing(self, threshold: float | int = 0.5):
        """
        удаляет столбцы, в которых доля
        пропущенных значений больше threshold. Пропуски в остальных столбцах
        заполняет средним значением/медианой/модой
        :param threshold: допустимая доля пропусков в столбце, иначе удаление
        :return: None
        """

        if type(threshold) in [int, float] and not 0 <= threshold <= 1:
            self.logger.error(f"Неверный threshold: {threshold}")
            raise ValueError(f"threshold должен быть в [0, 1], получен {threshold}")

        del_cols = []
        for title_col in self.dataframe.columns:
            num_missing = self.dataframe[title_col].isnull().sum()  # кол-во пропусков
            if num_missing > threshold * len(self.dataframe[title_col]):    # удаляем
                self.dataframe = self.dataframe.drop(columns=[title_col])
                del_cols.append(title_col)
            else:   # подставляем моду в пропуски
                fill_val = self.dataframe[title_col].mode()[0]
                self.dataframe[title_col] = self.dataframe[title_col].fillna(fill_val)

        if del_cols:
            self.logger.info(f'Удаленные столбцы: {del_cols}')

    def encode_categorical(self):
        """
        выполняет one-hot encoding всех строковых
        (категориальных) столбцов
        :return: None
        """
        categorical_cols = self.dataframe.select_dtypes(include=['str', 'object', 'category']).columns
        self.dataframe = pd.get_dummies(self.dataframe, columns=categorical_cols, dtype=bool)
        # print('Название всех столбцов после one-hot encoding:', *self.dataframe.columns)
        self.logger.info("Название всех столбцов после one-hot encoding: " + ', '.join(self.dataframe.columns))

    def normalize_numeric(self, method: Literal['minmax', 'std'] = 'minmax'):
        """
        нормализует числовые столбцы
        :param method:
        если method == 'minmax', применяется Min-Max нормализация;
        если method == 'std', применяется стандартизация
        :return: None
        """

        if not method in ['minmax', 'std']:
            self.logger.info("Для нормализации числовых столбцов необходимо передать 'minmax' или 'std' в метод normalize_numeric!")


        numeric_column = self.dataframe.select_dtypes(include=['int64', 'float64']).columns
        if method == 'minmax':  # (x - min)/(max - min)
            for title_col in numeric_column:
                min_val = self.dataframe[title_col].min()
                max_val = self.dataframe[title_col].max()
                if max_val > min_val:   # иначе деление на ноль
                    self.dataframe[title_col] = (self.dataframe[title_col] - min_val) / (max_val - min_val) # нормализуем столбец

        elif method == 'std':   # 	(x - mean) / std
            for title_col in numeric_column:
                std_val = self.dataframe[title_col].std()       # sqrt( Σ(x - mean)² / (n - 1) )
                mean_val = self.dataframe[title_col].mean()     # Σ(x) / n
                if std_val != 0:
                    self.dataframe[title_col] = (self.dataframe[title_col] - mean_val) / std_val


    def fit_transform(self, threshold: float | int = 0.5, method: Literal['minmax', 'std'] = 'minmax'):
        """
        выполняет базовые операции по очистке и трансформации табличных данных (remove_missing, encode_categorical, normalize_numeric)
        :param threshold: допустимая доля пропусков в столбце
        :param method:
        если method == 'minmax', применяется Min-Max нормализация;
        если method == 'std', применяется стандартизация
        :return: dataframe c удаленными столбцами (у которых указанная доля пропусков > ),
        с преобразованными категориальными столбцами в числовой формат и с нормализованными столбцами
        """
        self.remove_missing(threshold)
        self.encode_categorical()
        self.normalize_numeric(method)
        self.logger.info('Данные успешно обработаны!')
        return self.dataframe

if __name__ == '__main__':
    # california = fetch_california_housing()
    # dataframe = pd.DataFrame(california.data, columns=california.feature_names)
    dataframe = sns.load_dataset('titanic')
    DP = DataPreprocessor(dataframe)
    result = DP.fit_transform(0.25, 'minmax')
    print('\nПреобразованные данные:\n', result)

