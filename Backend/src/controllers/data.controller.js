import {asynchandler} from "../utils/asynchandler.js";
import {ApiError} from "../utils/ApiError.js";
import {ApiResponse} from "../utils/ApiResponse.js";
import { Data } from "../models/data.models.js";
import { User } from "../models/user.models.js";

const prediction = asynchandler(async (req, res) => {
    const { predicted } = req.body;
    const u = await User.findById(req.user._id);
    const data = await Data.create({
        user: u,
        predicted: predicted
    });
    const d = await Data.find({ user: u, predicted: predicted }).populate('user');
    return res.status(201).json(
        new ApiResponse(201,d,"Predicted data inserted succesfully")
    )
})

const actual = asynchandler(async (req,res)=>{
    const {id,actual} = req.body;
    const data = await Data.findById(id);
    if(!data)
        throw new ApiError(404,"Data not found");
    await Data.findByIdAndUpdate(id, { actual: actual }, { new: true });
    const d = await Data.findById(id).populate('user');
    return res.status(201).json(
        new ApiResponse(201,d,"Actual data inserted succesfully")
    )
})

const getHistory = asynchandler(async (req, res) => {
    const user = await User.findById(req.user._id);
    if(!user)
        throw new ApiError(404,"User not found");
    const h = await Data.find({ user: user._id }).populate('user', 'username email region');
    return res.status(201).json(
        new ApiResponse(201,h,"Data Sent")
    )
})

export { prediction, actual, getHistory };