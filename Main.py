import Many_sings_recoginision

def main():
    while True:
        print("Witaj w sign recognition and equation solver!")
        mode = input(f"Wybierz tryb:"
                     f"1 - rozpoznawanie działania/równania ze zdjęcia"
                     f"2 - rozpoznawanie działania/równania z nagrania"
                     f"3 - rozpoznawanie działania/równania z kamerki"
                     f"W dowolnym momencie możesz wpisać 'q' żeby wyjść z aplikacji")
        if mode == "1":
            isTest = input("Czy chcesz uruchomić program z własnym zdjęciem?")
            if isTest == "tak" or isTest == "Tak" or isTest == "TAK":
                path = input("Podaj ścieżkę do zdjęcia: ")
                print("Uruchamianie rozpoznawanie działania/równania ze zdjęcia w trybie dowolnym")
                Many_sings_recoginision.main(1, path)
            elif isTest == "nie" or isTest == "Nie" or isTest == "NIE":
                print("Uruchamianie rozpoznawanie działania/równania ze zdjęcia w trybie testowym")
                Many_sings_recoginision.main(1)
            elif isTest == "q":
                print("Opuszczanie aplikacji")
                break
            else:
                print("Komenda nie rozpoznana")
        elif mode == "2":
            isTest = input("Czy chcesz uruchomić program z własnym nagrniem?")
            if isTest == "tak" or isTest == "Tak" or isTest == "TAK":
                path = input("Podaj ścieżkę do nagrania: ")
                print("Uruchamianie rozpoznawanie działania/równania z nagrania w trybie dowolnym")
                Many_sings_recoginision.main(2, path)
            elif isTest == "nie" or isTest == "Nie" or isTest == "NIE":
                print("Uruchamianie rozpoznawanie działania/równania z nagrania w trybie testowym")
                Many_sings_recoginision.main(2)
            elif isTest == "q":
                print("Opuszczanie aplikacji")
                break
            else:
                print("Komenda nie rozpoznana")
        elif mode == "3":
            print("Uruchamianie rozpoznawanie działania/równania z kamerki")
            Many_sings_recoginision.main(3)
        elif mode == "q":
            print("Opuszczanie aplikacji")
            break
        else:
            print("Komenda nie rozpoznana")

if __name__ == "__main__":
    main()