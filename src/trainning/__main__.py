from trainning import Trainning

def main():
    t = Trainning("./data/data.csv")
    t.create_json()
    print("theta0: ", t.theta0, "theta1: ", t.theta1)

if __name__ == "__main__":
    main()
