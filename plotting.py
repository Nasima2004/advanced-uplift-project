import matplotlib.pyplot as plt

def plot_qini(inc_curve, random_curve=None, title='Qini curve'):
    plt.figure()
    plt.plot(inc_curve, label='model')
    if random_curve is not None:
        plt.plot(random_curve, label='random')
    plt.xlabel('Ranked population')
    plt.ylabel('Cumulative incremental response')
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    return plt.gcf()
