"""Global SDF batch in whole documents per optimizer update."""


def sdf_batch_size(arm: str) -> int:
    return 28 if arm == "local_value_grounded" else 8


if __name__ == "__main__":
    import sys
    print(sdf_batch_size(sys.argv[1]))
