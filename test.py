from engine import Value

def main():
    a = Value(1.0)
    b = Value(2.0)
    c = a + b
    d = c * b

    print(d._op)
    print(d._prev)

if __name__ == "__main__":
    main()