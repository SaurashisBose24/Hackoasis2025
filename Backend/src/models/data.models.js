import mongoose from "mongoose";

const dataSchema = new mongoose.Schema({
    user: {
        type: mongoose.Schema.Types.ObjectId,
        ref: 'User',
        required: true
    },
    predicted: {
        type: String,
        required: true
    },
    actual:{
        type: String,
        default: null
    }
});

export const Data = mongoose.model('Data', dataSchema);