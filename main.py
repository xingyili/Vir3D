from utils.utils import Seed_everything, get_args, get_seq_len
from data.data_utils import get_cv_dataloader, get_backtest_dataloader
from models.Regression.model import Regression
from train_and_eval.training_strategies import cross_validation, backtest
import argparse

def main(args_file):
    # 加载参数
    args = get_args(file_name=args_file)
    Seed_everything(seed=args.experiment['seed']) 
    print(args)

    # 加载模型
    model_class = Regression
    args.seq_len = get_seq_len(args.experiment['subtype'])
    print(f'seq_len{args.seq_len}')

    if args.training['strategy'] == 'cross_val':
        # 加载数据
        args.cv_train_loader_list, args.cv_val_loader_list, args.cv_test_loader_list = get_cv_dataloader(args)
        # 训练和测试模型
        cross_validation(args, model_class=model_class)
    elif args.training['strategy'] == 'backtest':
        # 加载数据
        args.backtest_train_loader_list, args.backtest_val_loader_list, args.backtest_test_loader_list, args.backtest_years = get_backtest_dataloader(args)
        # 训练和测试模型
        backtest(args, model_class=model_class)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default='H3N2-cv.yaml',
        help='配置文件名，位于 configs/ 目录下',
    )
    main(parser.parse_args().config)
