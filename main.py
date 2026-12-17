"""Single inference entry point. Edit config.py, then python main.py."""
import config as c


def main():
    if c.MODE == 'generate':
        from script.generate import main as run
    elif c.MODE == 'score':
        from script.score import main as run
    elif c.MODE == 'convert':
        from script.convert import main as run
    run()


if __name__ == '__main__':
    main()
