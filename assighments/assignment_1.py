import csv
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

def readHousePricesDataSet():
    dataSet = []
    with open("../datasets/house_prices_dataset.csv", newline="") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            dataSet.append(row)
        return dataSet


housePriceData = readHousePricesDataSet()

### total data set should be 10000 excluding the legend row
print("Total Data Set " + str(len(housePriceData) - 1))


## first 100 rows will be used for testing,
## and rest of the rows will be used for training

testSet = housePriceData[1:100]
trainSet = housePriceData[100:]

### features : square_feet, num_rooms, age, distance_to_city(km)
trainSetInputData = []

### output set
outputSetData = []

graphY = []

for row in trainSet:
    graphY.append(row[0])
    trainSetInputData.append(
        [float(row[0]),  ## square feet
         float(row[1]),  ## num_rooms
         float(row[2]),  ## age
         float(row[3])]  ## distance to city
    )
    ## prices
    outputSetData.append(float(row[4]))

# model 1: linear model
model = linear_model.LinearRegression()
model.fit(trainSetInputData, outputSetData)


# model 2: polynomial model
model2 = make_pipeline(PolynomialFeatures(2), linear_model.LinearRegression())
model2.fit(trainSetInputData, outputSetData)

### use test set to evaluate
for row in testSet:
    prediction1 = model.predict([[float(row[0]), float(row[1]), float(row[2]), float(row[3])]])
    prediction2 = model2.predict([[float(row[0]), float(row[1]), float(row[2]), float(row[3])]])
    print("Actual - " + str(row[4]) + ", [predicted linear model : "  + str(prediction1) + "] [predicted polynomial model : " + str(prediction2) + "]")
