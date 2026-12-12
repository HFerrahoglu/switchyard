import argparse

import uvicorn

from .app import create_app
from .config import load, load_env


def main() -> None:
    parser = argparse.ArgumentParser(prog="switchyard")
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    load_env()
    uvicorn.run(create_app(load(args.config)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
