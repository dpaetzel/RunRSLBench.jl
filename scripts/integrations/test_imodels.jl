using PyCall
using StatsBase

imodels = pyimport("imodels")

X, y, feature_names = imodels.get_clean_dataset("csi_pecarn_pred")

model = imodels.RuleFitClassifier().fit(X, y)
display(model.rules_)

model = imodels.RuleFitRegressor().fit(X, y)
display(model.rules_)
@show mean(abs.(model.predict(X) .- y))
